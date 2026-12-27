"""Paired runs: two model tracks improving two starting solvers each (amendment section 2, rollout P1·4).

    starter/.venv/bin/python -m fora.run --paired [SLUG ...]                   # pin, budget, both tracks, finalize
    starter/.venv/bin/python -m fora.paired finalize SLUG --run-id ID          # the common comparison alone
    starter/.venv/bin/python -m fora.paired show SLUG [--run-id ID]            # the paired record of a run

Generic: nothing here names a problem. The pieces it builds on: the one comparison rule (fora.selection), the shared
registry with eligibility (fora.registry, fora.release), the evaluator-only suite store (fora.suites) and C5 bound to
one winner (fora.coordinator._Run.release).

1. Freeze at run start (prepare; fora.run --paired at launch): the evaluation protocol (protocol.json, read-only: the
   resolved selection weights, thresholds, minimum case counts, repeat schedule and retries, the suite minimums and
   draw knobs, the reviewer and audit settings, the resource limits, the problem's registry key (specification,
   checker, environment) and the code revision, and (version 3, plan task 8) the whole effective configuration, the
   seeds and the reference rule, with its canonical digest, fora.config.protocol_digest, in the durable launch record
   launch.json and repeated in pin.json and budget.json; every later step (a queued budget, a resume, each track
   phase, the budget-hold rescue, finalize) authenticates it against those references before use (authenticate: a
   lost, malformed, rewritten or stripped protocol holds, issue 14; only a run demonstrably older than freezing is
   legacy) and runs under it, or holds with a difference report when the code or the problem's key changed), the
   experiment (the pinned model pair, fora.toml [paired]: Opus authors track
   opus-author and is A5 of gpt-author; one GPT model, pinned, authors gpt-author and is A5 of opus-author; no fallback
   list), the problem's ONE declared budget (budget.json), and the registry's eligible incumbent (pin.json): its exact
   bytes copied read-only to pinned/solve.py with their SHA-256 and the registry token; its recovery (the recorded
   candidate, reviewed formulation, optional A4 module and the loader version whose assembly reproduces the pinned
   bytes: releases made before commit 78ce7e5 carry the "legacy-1" loader, later ones before the compact
   serialization "legacy-2"). A release without editable source is a
   replay control only after qualification (fora.release.recheck: its bytes on the public cases and the registry's
   regression suite); A2 may migrate it into a NEW candidate inside each track. No eligible incumbent: both tracks
   develop their fresh solver only. Before the pin, every recorded solver whose failure was an answer over the 16 MiB
   limit under a spaced loader is recomposed with the current compact loader as a NEW candidate awaiting
   qualification (fora.registry.requalify_at_pin; pin.json "requalified"), which the rotation then offers to the
   common comparison like any archived candidate.
2. Budget (declare_budget): the problem's wall clock `compute_minutes` covers both tracks (in parallel) and both
   starting points; before any search, the time of the common comparison (every possible contender: two nominees per
   track, the control and every distinct eligible historical version of the registry, on the scored suites and gates
   with the registry's required regressions, the repeats and retries) and of C5 with Docker replay is reserved
   (`final_minutes` at least), and the rule that reduces the shortlist when time runs short is declared. The estimate
   is CALIBRATED (calibrate, CALIBRATION_RULE; review of 22 December: 7496-8349 s reserved, 711-1143 s used) from the
   problem's own measured finalize steps under the same registry key and limits: the safety factor ([paired]
   calibration_factor) x the measured seconds per contender case run, never above the pessimistic model, which stays
   the rule without such a step (budget.json "calibration": sources, per-contender seconds, factor). The tracks'
   window must hold their planned work (implementation plan task 1, [paired] plan_work, fora.track_lines.WORK_RULE,
   budget.json "work": the shared preparation and fresh build as observed, the audit, A6's loop, every reserved line's
   references, checks, protected window and nomination; plan task 13, with [strategy] hybrid on: HR and each line's
   five-variant development ablation), tried at levels full, no-ablation (only with an ablation: it is dropped first),
   variants (B and one finalist reserved), incumbent (the secondary fresh line not reserved), each with the comparison
   reduced first, then "short" (the
   development minimum alone). Issue 13: the plan (plan_budget) counts only what can run (each track's real starting points, an ELIGIBLE control: never a
   suspended pin), keeps the [fallback] reserve apart when there is no eligible control and protects [paired]
   dev_min_minutes for the tracks: the historical batch is at most [paired] plan_historical (default 1) versions, the
   first of a deterministic rotation, and is reduced first (the rest deferred, recorded in the registry's deferred.json,
   admitted at finalize from spare time or taken first next time; plan task 9: diagnostic-only and ineligible versions
   never take a slot, ROUTE_RULE, and a reproducibly repaired release takes a predeclared slot first, REPAIR_RULE),
   then the reserved nominee slots down to one per
   track; when even that cannot fit the budget HOLDS ("hold"): no track starts, the eligible incumbent stays, and with
   none the guaranteed chain designates a solver at finalize (held_budget). The tracks get the rest (budget.json
   "tracks_window_s") as an absolute deadline ([run] deadline_at); each track splits its window, A3/A4 iterations and
   calls between its starting points, a line's unused share passing to the next (recorded per line). The clock starts
   when the problem's work starts: fora.run --paired pins every problem at launch, but declares a problem's budget only
   when a slot is free for both its tracks, which then start together (fora.run.pipeline gangs), so a problem that
   waits for a slot loses none of its window and neither track starts ahead of the other. That deadline is each
   track's authoritative limit in every phase ([budget] compute_minutes never clips it, fora.coordinator.phase_clock),
   and a resumed run (fora.run --paired --run-id) keeps its declared budget and pin (resumed_budget): never a new clock.
3. Both tracks run their phases (fora.coordinator in paired mode, `[run] paired` = pin.json): the fresh solver through
   C0-C2 without the incumbent, A6 probing both starting solvers, A3/A4 per parent, B/H/C/HC per parent on
   development cases, A5's C3/C4 on the nominee, the opposite-model audit of A5's tests; C5 deferred. A review that is
   not independent (no reviewer model answered, a model outside the pinned pair, the authors' model family) is HOLD.
4. finalize, after BOTH tracks closed: the shortlist (at most one reviewed nominee per starting point per track; its
   bytes, review binding, independence, experiment and audit re-checked; deduplicated by exact SHA-256; the unchanged
   incumbent added once as the control), reduced by the declared rule when the time left cannot hold the comparison
   (nominees by development gain, then historical versions, the longest-eligible first; never the control, never a
   case; still too long: the comparison is held before any validation case runs, and the guaranteed fallback chain
   keeps its own reserve; the need is calibrated as the reserve was); when the planned shortlist fits with time to
   spare, the unused nominee slots and the spare time go to the historical versions the plan deferred, in rotation
   order, one at a time while the comparison with each still fits (ADMISSION_RULE, declared in budget.json;
   paired.json time_check "admitted"); then ONE fora.selection.head_to_head on the scored suites both tracks' A5 froze
   before search (opened here for the first time; a missing one is drawn fresh from that track's A5 generator), with
   the control as the incumbent and every ELIGIBLE historical version of the registry as a contender too (amendment
   section 1; deduplicated by exact hash, suspended ones never; paired.json "historical"); the suites retire with the
   decision; C5 on the one winner (its track's A5, the model opposite its authors; a fresh final suite bound to it;
   Docker replay; the same C5 on the exact bytes when a historical version wins, _republish); publication through
   the registry, atomic against the token pinned at run start, advanced only by the experiment's own updates (the
   comparison's suspension of a failing control and its archived settlements, and a verified track of this run that
   suspended the pinned incumbent, whose witnesses the winner then faces in the gates or in C5). A pinned incumbent
   suspended at its qualification or during the run is measured as a NON-COMPETING reference on the scored cases
   (step 5b; one cost model admits and runs it, reference_cost; when it cannot run, why is recorded and its comparison
   marked unavailable; never C5's time, never a gate): the winner's V and
   Q against it are recorded, and a winner worse on ordinary validation is flagged quality_regression (registry note,
   package build warning), never blocked. With no eligible incumbent afterwards the guaranteed chain designates the
   best available solver (decision 3, paired.json "fallback"), every shortlisted solver measured under identical
   conditions. Unused and reassigned compute is recorded (paired.json "budget"),
   and the step's measured time (paired.json "timing": setup, comparison, C5) calibrates the problem's next plans.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import stat
import sys
import time
from dataclasses import replace
from pathlib import Path

from fora import changes, combined, config, engine, experience, failures, registry, selection, suites, tasks, track_lines
from fora import fallback as fallbacks
from fora import release as releases
from fora import required as required_list
from fora import round as rounds
from fora.types import (ADV_VALIDATION, PASS, REGRESSION, VALIDATION, Budget, BudgetExceeded,
                        Candidate, Case, Context, Formulation, Kit)

PIN = "pin.json"
BUDGET = "budget.json"
DISPATCH = "dispatch.json"  # one immutable binding of the pin and the actual grant, written when the clock starts
PROTOCOL = "protocol.json"
RECORD = "paired.json"
FINAL = "final"
PINNED = "pinned"
CONTROL = "control"
REFERENCE = "reference"  # the pinned incumbent suspended during the run: measured, never a contender (finalize 5b)
LINES = ("incumbent", "fresh")
SHORT = {"opus-author": "O", "gpt-author": "G", combined.TEAM: "T"} | {
    folder: f"V{side[:1].upper()}" for side, folder in combined.VERIFIERS.items()}
AUDIT_DEFAULT = "hold"  # [paired] audit (decision 1): a confirmed defect in A5's tests holds the nominees until corrected


def _now() -> float:
    return round(time.time(), 3)


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def _freeze_file(path: Path) -> None:
    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _write_once(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    path.write_bytes(data)
    _freeze_file(path)


def track_names(settings) -> list[str]:
    """The paired run's two tracks, in [tracks] order: one per side of [paired] tracks. A combined run has one: the
    team."""
    if combined.enabled(settings):
        return [combined.TEAM]
    sides = config.paired_sides(settings.paired)
    order = [str(n) for n in (settings.tracks.get("order") or [])] or list(sides)
    names = [n for n in order if n in sides] + [n for n in sides if n not in order]
    if len(names) != 2:
        raise ValueError(f"a paired run needs exactly two tracks, one per side; [paired] tracks gives {sides}")
    return names


def kit_sources(run_dir: Path, settings) -> dict[str, Path]:
    """The folders whose A5 kits, tests' audits and sealed suites finalize uses: the tracks themselves, or a combined
    run's two verifier folders. In each: coordinator.KIT, a5_private/suites/ (the generators), state.json, and suites
    frozen in the store under the run key "<slug>/<run id>/<folder>" and the track name <folder>."""
    names = combined.VERIFIERS.values() if combined.enabled(settings) else track_names(settings)
    return {n: Path(run_dir) / n for n in names}


def short(name: str) -> str:
    return SHORT.get(name) or name[:1].upper()


# ------------------------------------------------------------------------------------------- pin


def pin_incumbent(settings, problem, run_dir: Path, *, python: str, log=print, qualify: bool = True) -> dict:
    """Freeze the registry's eligible incumbent at run start (module docstring, step 1). Writes pinned/ and pin.json
    (read-only) and returns the pin. The registry is only read (a qualification failure on the registry's own
    regression suite suspends the hash, as a rollback recheck would)."""
    run_dir = Path(run_dir)
    folder = run_dir / PINNED
    folder.mkdir(parents=True, exist_ok=True)
    key = registry.key_of(problem, settings)
    # reviewer P0: a solver whose recorded failure is an answer over the size limit under an earlier (spaced) loader is
    # recomposed with the current compact loader as a NEW candidate awaiting qualification, before the budget reads
    # the rotation; never eligible here, the original never un-suspended (fora.registry.requalify_loader)
    requalified = registry.requalify_at_pin(settings, key, actor=f"paired {problem.slug}/{run_dir.name}", log=log)
    view = registry.view(settings, key)
    experiment = combined.experiment(settings)
    pin = {"time": _now(), "problem": problem.slug, "experiment": experiment, "key": key, "key_id": view["key_id"],
           "registry": str(registry.location(settings)), "token": view["token"], "sha256": view["incumbent"],
           "editable": False, "loader": None, "qualified": None}
    launch = _read(run_dir / LAUNCH, None)
    if isinstance(launch, dict) and launch.get("protocol_digest"):  # plan task 8: the pin repeats the launch digest
        pin |= {"launch_version": LAUNCH_VERSION, "protocol_digest": launch["protocol_digest"]}
    if requalified:
        pin["requalified"] = [{k: r.get(k) for k in ("sha256", "outcome", "new_sha256", "loader_from", "why")}
                              for r in requalified]
    sha = view["incumbent"]

    def save_pin():
        # Freeze evidence after qualification (a disqualified incumbent cannot be the success example).
        # Dispatch authenticates this record and a resume reads it without scanning newer experiments.
        policy = combined.policy(settings)
        if policy.enabled and policy.continuity:
            pin["experience"] = experience.snapshot(settings, problem, key, run_dir, log)
        _write_once(run_dir / PIN, json.dumps(pin, indent=2, default=str).encode())

    if sha is None:
        pin["why"] = "no eligible incumbent in the registry: a first run (both tracks develop their fresh solver)"
        save_pin()
        log(f"pin: {pin['why']}")
        return pin
    data = registry.solver_bytes(settings, key, sha)  # checked against its hash
    _write_once(folder / "solve.py", data)
    record = registry.record(settings, key, sha) or {}
    info = record.get("info") or {}
    if sha in registry.protected(registry.home(settings, key)):
        pin["protected"] = True
    pin.update(path=str(folder / "solve.py"), candidate_id=info.get("candidate"), origin=info.get("origin"),
               run=info.get("run"), version=info.get("ledger_version") or f"r-{sha[:12]}",
               reviews=list(record.get("reviews") or []), defects=list(record.get("defects") or []))
    parent = registry.record_dir(settings, key, sha) / "parent"
    candidate_file, formulation_file = parent / "candidate.json", parent / "formulation.json"
    text = data.decode()
    pin["loader_found"] = engine.loader_of(text)
    if candidate_file.is_file():
        try:
            cand = Candidate.from_dict(json.loads(candidate_file.read_text()))
        except (OSError, ValueError, TypeError) as error:
            cand = None
            pin["why"] = f"the recorded candidate is unreadable ({type(error).__name__}): replay control only"
        if cand is not None and engine.has_loader(cand.solver):
            pin["why"] = "the recorded solver body already holds a loader: never composed again; replay control only"
        elif cand is not None:
            matched = next((name for name in engine.LOADERS
                            if releases.sha256(engine.compose(cand.solver, cand.strengthening, loader=name)) == sha), None)
            _write_once(folder / "candidate.json", candidate_file.read_bytes())
            if formulation_file.is_file():
                _write_once(folder / "formulation.json", formulation_file.read_bytes())
                pin["formulation"] = str(folder / "formulation.json")
            pin["candidate"] = str(folder / "candidate.json")
            if matched:
                pin.update(editable=True, loader=matched, module=bool(cand.strengthening),
                           why=f"editable: the recorded candidate{' with its A4 module' if cand.strengthening else ''} "
                               f"reproduces the pinned bytes with the {matched} loader")
            else:
                pin["why"] = "the recorded source does not reproduce the pinned bytes with any known loader: replay control only"
    else:
        pin["why"] = "no editable source on record (a legacy release): replay control only after qualification"
    if qualify:
        try:  # the outputs and logs stay in the run folder (pinned/qualification/); details per failed case
            check = releases.recheck(settings, problem.slug, problem, python, text, workers=int(settings.run.get("workers", 2)),
                                     keep=folder / "qualification")
        except Exception as error:  # noqa: BLE001
            check = {"ok": False, "failed": [], "unmeasured": [], "error": f"{type(error).__name__}: {error}"}
        pin["qualification"] = {k: check.get(k) for k in ("ok", "cases", "public", "regression", "failed", "unmeasured",
                                                        "error", "regression_cases", "details")}
        pin["qualified"] = bool(check.get("ok"))
        if check.get("failed"):  # a confirmed failure on public or registry regression cases: never eligible again
            # issue 21: the exact failed cases go with the suspension (failed_by per case, with the captured detail)
            failed_cases = failures.witnesses(check, [*problem.public, *registry.regression_cases(settings, key)])
            after = registry.suspend(settings, key, sha, why=f"paired-run qualification failed on {check['failed'][:10]}",
                                     witnesses=failed_cases, actor=f"paired {problem.slug}/{run_dir.name}")
            pin["qualification"]["witnesses"] = [c["name"] for c in failed_cases]
            # The registry records non-public failures of protected champions without suspending them.
            pin["suspended"] = sha in after["suspended"]
            pin["token"] = after["token"]
    save_pin()
    log(f"pin: incumbent {sha[:12]} ({pin.get('version')}): {pin.get('why')}; qualified {pin.get('qualified')}")
    return pin


# ------------------------------------------------------------------------------------------- protocol


PROTOCOL_VERSION = 3  # 3 (plan task 8): the whole effective configuration, the seed blocks and the reference rule
#                       2: the problem section binds the whole registry key (specification, checker, environment)
PROTOCOL_VERSIONS = (2, PROTOCOL_VERSION)  # the versions this code authenticates (issue 14); any other holds
LAUNCH = "launch.json"  # the durable launch record (plan task 8): the protocol digest, written once at freezing
LAUNCH_VERSION = 1
# Legacy runs (plan task 8). Protocol freezing arrived with commit 617955b (21 December 2026, 01:14:44 +0530). A run is
# finalized as LEGACY (the current settings apply, said so) only when it is DEMONSTRABLY older: no protocol.json, no
# launch.json, no protocol digest in pin.json or budget.json, none of the fields every later budget.json carries
# (MODERN_MARKERS), and its pin and budget both made before FREEZING_SINCE. Any other run whose protocol or digest is
# missing HOLDS: a deleted file or a stripped digest never turns a modern run into a legacy one.
FREEZING_SINCE = 1797795884.0
MODERN_MARKERS = ("protocol_digest", "launch_version", "contenders", "reduction_rule", "admission_rule", "plan", "work",
                  "calibration", "hold")
# The configuration keys a paired track's worker receives from its own process (fora.paired.track_sets): per-track,
# never compared with the frozen configuration (the budget's per-track calls are declared in budget.json).
WORKER_KEYS = (*config.PROCESS_KEYS, "budget.calls")
REFERENCE_RULE = ("every scored case (ordinary and adversarial validation) is scored against its checker-verified "
                  "witness objective (expected feasible true and a finite witness_objective), fixed before any "
                  "contender runs, with the official direction-aware score; a case without one is excluded with the "
                  "reason (fora.selection.reference)")
SEED_RULE = ("round 0 runs every case once; round k of the repeat subset passes seed k to a solve() that takes one; "
             "a retry reruns the same round with the same seed for every contender (fora.selection.measure)")


def promotion_policy(settings, *, matched_pilot=False) -> selection.Policy:
    """Protect every scored case of an eligible control, up to [combined] drop_tolerance (a smaller loss is noise).
    Use one rule for both arms of a matched pilot. In a combined run extreme cases only advise."""
    policy = selection.Policy.from_settings(settings)
    if combined.enabled(settings) or matched_pilot:
        rules = combined.policy(settings)
        return replace(policy, worst_drop=min(rules.drop_tolerance, policy.worst_drop), matched=True,
                       advisory=rules.extremes == "advisory")
    return policy


def resolved_protocol(settings, problem, *, code: dict | None = None) -> dict:
    """The evaluation protocol a paired run is judged by (issue 14, plan task 8), resolved from the settings with every
    default filled in: the selection policy (weights, thresholds, minimum case counts, repeat schedule, retries, screen),
    the suite minimums and the knobs of fresh draws, the reviewer and audit settings (the pinned model pair), the
    resource limits, the release settings, the problem's registry key (specification, checker and environment digests,
    fora.registry.key_of) and objective direction, the seed blocks and repeat seeds, the reference rule, the WHOLE
    effective configuration (every fora.toml section with the launch's --set overrides, the process keys left out:
    config.configuration; it binds the budgets, the strategy flags and any section added later without naming it)
    and the code revision (fora.config.code_revision)."""
    from dataclasses import asdict

    from fora import strategy  # plan task 10: the [strategy] entry below
    from fora.agents import a5_checker as a5
    from fora.agents import a6_adversary as a6

    key = registry.key_of(problem, settings)
    policy = selection.Policy.from_settings(settings)
    data = settings.data or {}
    found = data.get("suites") or {}
    cfg, tcfg = settings.paired, settings.tracks
    experiment = combined.experiment(settings)
    return {
        "version": PROTOCOL_VERSION, "dispatch_version": 1,
        "selection": asdict(policy),
        "suites": {"validation_min": int(found.get("validation_min", suites.MINIMUM[VALIDATION])),
                   "adversarial_min": int(found.get("adversarial_min", suites.MINIMUM[ADV_VALIDATION])),
                   "final_min": int(found.get("final_min", suites.MINIMUM[suites.FINAL])),
                   "final_typical": int(found.get("final_typical", 1))},
        "datasets": {k: data.get(k) for k in ("validation", "adversarial_validation", "final_stress", "tiny_cases",
                                              "checker_share")},
        "review": {"experiment": experiment["id"], "pair": experiment["pair"], "tracks": experiment["tracks"],
                   "cross_reviewer": "opposite", "cross_calls": int(tcfg.get("cross_calls", 6)),
                   "audit": str(cfg.get("audit", AUDIT_DEFAULT)).lower(), "audit_calls": int(cfg.get("audit_calls", 2))},
        "limits": {"time_limits": {c.name: int(c.time_limit) for c in problem.public},
                   "workers": int(settings.run.get("workers", 2)), "docker": bool(settings.run.get("docker", True)),
                   "docker_stress": settings.run.get("docker_stress", "all"),
                   "docker_regressions": settings.run.get("docker_regressions", "all"),
                   "memory_mb": engine.MEMORY_MB, "solution_bytes": engine.MAX_SOLUTION_BYTES,
                   "open_files": engine.MAX_OPEN_FILES, "checker_timeout_s": engine.CHECKER_TIMEOUT_S,
                   "host_sleep_s": engine.HOST_SLEEP_S, "host_sleep_reruns": engine.HOST_SLEEP_RERUNS},
        "release": {"post_check": str(selection.section(settings, "release").get("post_check", "public")),
                    "combined_worst_drop": promotion_policy(settings, matched_pilot=True).worst_drop,
                    "combined_extremes": combined.policy(settings).extremes,
                    "combined_ordering": "matched_mean",
                    "fallback_reserve_minutes": float(selection.section(settings, "fallback").get("reserve_minutes", 10))},
        "problem": {"slug": problem.slug, "specification": key["spec"], "checker": key["checker"],
                    "environment": key["env"], "key_id": registry.key_id(key), "direction": problem.direction},
        "seeds": {"rule": SEED_RULE, "repeats": policy.repeats, "a5_blocks": dict(a5.SEED_BLOCKS),
                  "a6_blocks": dict(a6.SEEDS), "draw_offsets": {"comparison": 100, "fallback": FALLBACK_DRAW}},
        "references": {"rule": REFERENCE_RULE, "direction": problem.direction,
                       "scored": dict(selection.GROUPS), "weights": dict(policy.weights)},
        "configuration": config.configuration((settings.extra or {}).get("sections")),
        "code": dict(code) if code is not None else config.code_revision(),
        # plan task 10: [strategy] settings, budgets, template digests, seed schedule and disabled-mode behaviour
        "strategy": strategy.protocol_entry(settings),
    }


def protocol_overrides(saved: dict) -> dict:
    """The fora.toml sections (as config.load overrides) that reproduce a saved protocol's settings. A protocol of
    version 3 carries the whole configuration: it replaces fora.toml (config.FROZEN). A version 2 protocol restores its
    resolved sections only."""
    if isinstance(saved.get("configuration"), dict):
        return {config.FROZEN: saved["configuration"], "tracks": {"cross_reviewer": "opposite"}}
    review, limits, release = saved.get("review") or {}, saved.get("limits") or {}, saved.get("release") or {}
    out = {"selection": dict(saved.get("selection") or {}),
           "data": {"suites": dict(saved.get("suites") or {})}
           | {k: v for k, v in (saved.get("datasets") or {}).items() if v is not None},
           "paired": {k: review[k] for k in ("audit", "audit_calls") if k in review},
           "tracks": {"cross_reviewer": "opposite"} | ({"cross_calls": review["cross_calls"]} if "cross_calls" in review else {}),
           "run": {k: limits[k] for k in ("workers", "docker", "docker_stress", "docker_regressions") if k in limits},
           "release": {"post_check": release["post_check"]} if "post_check" in release else {},
           "fallback": {"reserve_minutes": release["fallback_reserve_minutes"]}
           if "fallback_reserve_minutes" in release else {}}
    if review.get("pair"):
        out["paired"] |= {side: model for side, model in review["pair"].items()}
    if review.get("tracks"):
        out["paired"]["tracks"] = dict(review["tracks"])
    return {k: v for k, v in out.items() if v}


def _comparable(saved: dict, other: dict) -> dict:
    """`other` restricted to what a saved protocol of an earlier version binds (its top-level fields, its version):
    a version 2 protocol is compared on what it froze, never on what version 3 added."""
    if int(saved.get("version") or 0) >= PROTOCOL_VERSION:
        return other
    return {k: v for k, v in other.items() if k in saved} | {"version": saved.get("version")}


def launched(run_dir: Path) -> bool:
    """Whether the run already launched: its launch record, pin or budget exists (then a protocol is authenticated,
    never frozen again)."""
    return any((Path(run_dir) / name).exists() for name in (LAUNCH, PIN, BUDGET, DISPATCH))


def _record_digest(record: dict) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _dispatch_problems(run_dir: Path, *, budget: dict | None = None, pin: dict | None = None) -> list[str]:
    """A queued run has no grant yet. A dispatched run cannot replace the pin, re-plan, or restart its clock."""
    path = run_dir / DISPATCH
    if not path.exists():
        if (run_dir / BUDGET).exists() or budget is not None or any(run_dir.glob("*/state.json")):
            return [f"{DISPATCH} missing from an already dispatched run"]
        return []
    record = _read(path)
    if not isinstance(record, dict) or record.get("version") != 1:
        return [f"{DISPATCH} missing, malformed or unsupported"]
    problems = []
    for name, given in ((PIN, pin), (BUDGET, budget)):
        data = _read(run_dir / name)
        if not isinstance(data, dict):
            problems.append(f"{name} missing or malformed after dispatch")
        elif record.get(name) != _record_digest(data) or (given is not None and _record_digest(given) != record[name]):
            problems.append(f"{name} changed after dispatch")
    return problems + rounds.problems(run_dir, _read(run_dir / BUDGET, None))


def _launch_settings(settings, saved: dict | None):
    """Use the launch configuration even when a queued problem resumes in a new process."""
    if not isinstance((saved or {}).get("configuration"), dict):
        return settings
    frozen = config.load(overrides=protocol_overrides(saved))
    frozen.root = settings.root
    return frozen


def freeze_protocol(settings, problem, run_dir: Path, *, sets: list[str] | None = None, log=print) -> dict:
    """Save the resolved evaluation protocol at launch (protocol.json, read-only, written once) with its digest
    (fora.config.protocol_digest) and the durable launch record naming that digest (launch.json, read-only), which
    pin.json and budget.json repeat. Returns the protocol. A run that already launched (a resume) is never frozen
    again: its saved protocol is authenticated (authenticate) and returned with "integrity" listing what failed
    (empty: authentic); a protocol missing from a launched run stays missing (the run holds)."""
    run_dir = Path(run_dir)
    path = run_dir / PROTOCOL
    if path.exists() or launched(run_dir):
        saved, problems = authenticate(run_dir)
        if problems:
            log("protocol: HOLD, the protocol frozen at launch cannot be authenticated: " + "; ".join(problems))
        return dict(saved or {}) | {"integrity": problems}
    protocol = resolved_protocol(settings, problem) | {"time": _now(), "sets": list(sets or [])}
    protocol["digest"] = config.protocol_digest(protocol)
    _write_once(path, json.dumps(protocol, indent=2, default=str).encode())
    _write_once(run_dir / LAUNCH, json.dumps({"version": LAUNCH_VERSION, "time": protocol["time"],
                                              "problem": problem.slug, "protocol_digest": protocol["digest"],
                                              "protocol_version": protocol["version"]}, indent=2).encode())
    log(f"protocol: frozen {protocol['digest'][:12]} (code {protocol['code']['digest'][:12]}"
        + (f", commit {str(protocol['code']['commit'])[:12]}" if protocol["code"].get("commit") else "") + ")")
    return protocol


def launch_digests(run_dir: Path, *, budget: dict | None = None, pin: dict | None = None,
                   expected: str | None = None) -> dict[str, str | None]:
    """The protocol digest each launch reference names: launch.json, pin.json and budget.json (read from the run
    folder unless given), and `expected` (a worker's run.protocol_digest). launch.json always counts (None: unreadable
    or without a digest). A pin or budget counts when it names a digest or carries the launch_version marker this code
    writes with one (None then: its digest was stripped); one made without a frozen protocol (older code, a caller
    that never froze one) is left out, and so is an absent one."""
    run_dir = Path(run_dir)
    out: dict[str, str | None] = {}
    if (run_dir / LAUNCH).exists():
        launch = _read(run_dir / LAUNCH, None)
        out[LAUNCH] = (launch.get("protocol_digest") or None) if isinstance(launch, dict) else None
    for name, given in ((PIN, pin), (BUDGET, budget)):
        record = given if given is not None else (_read(run_dir / name, None) if (run_dir / name).exists() else None)
        if record is None and not (run_dir / name).exists():
            continue
        if not isinstance(record, dict):
            out[name] = None  # present but unreadable
        elif record.get("protocol_digest") or "launch_version" in record:
            out[name] = record.get("protocol_digest") or None
    if expected:
        out["worker (run.protocol_digest)"] = str(expected)
    return out


def legacy_run(run_dir: Path, *, budget: dict | None = None, pin: dict | None = None) -> str | None:
    """Why a run with no protocol and no digest anywhere is DEMONSTRABLY older than protocol freezing (None: it is
    not, so it must hold). See FREEZING_SINCE."""
    run_dir = Path(run_dir)
    budget = budget if budget is not None else _read(run_dir / BUDGET, None)
    pin = pin if pin is not None else _read(run_dir / PIN, None)
    if not isinstance(budget, dict):
        return None
    markers = [k for k in MODERN_MARKERS if k in budget]
    if markers:
        return None
    stamps = [budget.get("declared"), *([pin.get("time")] if isinstance(pin, dict) else [])]
    if not stamps or not all(isinstance(t, (int, float)) and not isinstance(t, bool) and t < FREEZING_SINCE
                             for t in stamps):
        return None
    return ("a run prepared before protocol freezing existed (commit 617955b): its launch record names no protocol, "
            "carries none of the fields of later launches and was declared before "
            + time.strftime("%Y-%m-%d %H:%M", time.gmtime(FREEZING_SINCE)) + " UTC")


def authenticate(run_dir: Path, *, budget: dict | None = None, pin: dict | None = None,
                 expected: str | None = None) -> tuple[dict | None, list[str]]:
    """The protocol frozen at launch, authenticated against every launch reference (issue 14, plan task 8): (saved,
    problems); problems non-empty -> hold before anything is used. The references (launch_digests: launch.json, pin.json,
    budget.json and a worker's run.protocol_digest) must agree; protocol.json must be readable, a JSON object of a
    version this code reads (PROTOCOL_VERSIONS), and its recomputed canonical digest must equal its own recorded digest
    and every reference. A key this code does not know is never rejected: the digest covers it. (None, []) only for a
    run demonstrably older than freezing (legacy_run); a modern run whose protocol or digests are gone holds."""
    run_dir = Path(run_dir)
    path = run_dir / PROTOCOL
    refs = launch_digests(run_dir, budget=budget, pin=pin, expected=expected)
    named = {k: v for k, v in refs.items() if v}
    if not named:
        if path.exists():
            return None, [f"{PROTOCOL} exists but no launch record (launch.json, pin.json, budget.json) names a protocol "
                          "digest: it cannot be authenticated"]
        if not (run_dir / DISPATCH).exists() and legacy_run(run_dir, budget=budget, pin=pin):
            return None, []
        made = (pin if pin is not None else _read(run_dir / PIN, None)) or {}
        modern_pin = isinstance(made, dict) and isinstance(made.get("time"), (int, float)) and \
            float(made["time"]) >= FREEZING_SINCE
        if not refs and not (run_dir / BUDGET).exists() and not (run_dir / DISPATCH).exists() and budget is None and not modern_pin:
            return None, []  # nothing launched here under freezing yet: nothing to authenticate
        return None, [f"{PROTOCOL} and every launch reference to it are missing, on a run prepared after protocol "
                      f"freezing existed (references found: {sorted(refs) or 'none'}): the protocol was lost or its "
                      "digests were stripped"]
    problems = []
    if len(set(named.values())) > 1:
        problems.append("the launch references disagree on the protocol: "
                        + ", ".join(f"{k} {str(v)[:12]}" for k, v in sorted(named.items())))
    stripped = sorted(k for k, v in refs.items() if not v)
    if stripped:
        problems.append(f"the launch reference(s) {stripped} name no protocol digest although {sorted(named)} do: "
                        "a digest was stripped")
    launch = next(iter(named.values()))
    if not path.is_file():
        return None, [*problems, f"{PROTOCOL} is missing although the launch record names protocol {str(launch)[:12]}"]
    try:
        saved = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return None, [*problems, f"{PROTOCOL} is unreadable or malformed ({type(error).__name__})"]
    if not isinstance(saved, dict):
        return None, [*problems, f"{PROTOCOL} is malformed (a JSON {type(saved).__name__}, not an object)"]
    if saved.get("version") not in PROTOCOL_VERSIONS:
        problems.append(f"{PROTOCOL} has version {saved.get('version')!r}; this code authenticates "
                        f"{list(PROTOCOL_VERSIONS)} only")
    recomputed = config.protocol_digest(saved)
    if saved.get("digest") != recomputed:
        problems.append(f"{PROTOCOL} changed after it was frozen: its recorded digest {str(saved.get('digest'))[:12]} "
                        f"does not match its content ({recomputed[:12]})")
    for name, digest in sorted(named.items()):
        if digest != recomputed:
            problems.append(f"{PROTOCOL} is not the protocol frozen at launch: its content digest {recomputed[:12]} "
                            f"differs from the launch record's ({name}) {str(digest)[:12]}")
    if saved.get("dispatch_version") or (run_dir / DISPATCH).exists():
        problems.extend(_dispatch_problems(run_dir, budget=budget, pin=pin))
    return saved, problems


def load_protocol(run_dir: Path, budget: dict) -> tuple[dict | None, list[str]]:
    """Finalize's view of authenticate (the launch metadata, budget.json read first): (saved, problems)."""
    return authenticate(run_dir, budget=budget)


def apply_protocol(saved: dict | None, overrides: dict, problem, root, *,
                   integrity: list[str] | None = None) -> tuple[dict, dict]:
    """(overrides, report) for finalize and the budget-hold rescue: the saved protocol's settings (version 3: its
    whole configuration in place of fora.toml, config.FROZEN) over `overrides` (the process's own --set items), and
    the difference report: every field changed since launch ("differences", reproduced from the saved protocol), and
    what the saved protocol cannot restore ("unrestorable": the code revision, the problem's registry key
    (specification, checker, environment) or limits, a setting no override reaches): then "held". `integrity`
    (authenticate's problems: a protocol the launch recorded is missing, malformed, of an unknown version, rewritten,
    or its digests stripped) holds too, with nothing applied (issue 14)."""
    from fora import tracks

    code = config.code_revision()
    now = resolved_protocol(tracks._load(overrides, None, root), problem, code=code)
    if integrity:
        return overrides, {"frozen": True, "held": True, "integrity": list(integrity),
                           "digest": (saved or {}).get("digest"), "digest_now": config.protocol_digest(now),
                           "differences": config.protocol_differences(saved, _comparable(saved, now)) if saved else [],
                           "applied": "nothing: the protocol frozen at launch cannot be authenticated",
                           "unrestorable": [], "code": {"launch": (saved or {}).get("code"), "now": code}}
    if not saved:
        return overrides, {"frozen": False, "held": False, "integrity": [], "digest_now": config.protocol_digest(now),
                           "legacy": True,
                           "why": "a run demonstrably older than protocol freezing (no protocol.json, no launch record "
                                  "or digest, declared before it existed): the current settings apply"}
    if isinstance(saved.get("configuration"), dict):  # version 3: the frozen configuration replaces fora.toml and the
        merged = protocol_overrides(saved)            # process's own --set items; only its process keys pass
        for dotted in config.PROCESS_KEYS:
            section, _, name = dotted.partition(".")
            if name in (overrides.get(section) or {}):
                merged.setdefault(section, {})[name] = overrides[section][name]
        merged["tracks"] = {**merged.get("tracks", {}), "cross_reviewer": "opposite"}
    else:
        merged = {section: dict(values) for section, values in overrides.items()}
        for section, values in protocol_overrides(saved).items():
            merged[section] = {**merged.get(section, {}), **values}
    effective = resolved_protocol(tracks._load(merged, None, root), problem, code=code)
    changed = config.protocol_differences(saved, _comparable(saved, now))
    left = config.protocol_differences(saved, _comparable(saved, effective))
    return merged, {"frozen": True, "integrity": [], "digest": saved.get("digest"), "version": saved.get("version"),
                    "digest_now": config.protocol_digest(now),
                    "digest_used": config.protocol_digest(_comparable(saved, effective)), "differences": changed,
                    "applied": "saved protocol" if changed else "unchanged", "unrestorable": left, "held": bool(left),
                    "code": {"launch": saved.get("code"), "now": code}}


def _worker_items(sets: list[str] | None) -> list[tuple[list[str], object]]:
    """The --set items of a worker that are its own (WORKER_KEYS), parsed as TOML values."""
    import tomllib

    out = []
    for item in sets or []:
        if "=" not in item:
            continue
        dotted, text = item.split("=", 1)
        dotted = dotted.strip()
        if not any(dotted == k or dotted.startswith(k + ".") for k in WORKER_KEYS):
            continue
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:
            value = text
        out.append((dotted.split("."), value))
    return out


def worker_settings(settings, sets: list[str] | None):
    """A paired track's worker settings (fora.coordinator.build_context, plan task 8): authenticated against the launch
    references, the configuration frozen at launch replaces fora.toml (config.FROZEN) and only the worker's own keys
    (WORKER_KEYS: its track, pin, deadline, launch digest and per-track calls) come from its --set items, so an edit of
    fora.toml during the run never reaches a worker. A protocol that cannot be authenticated (or a version 2 one,
    without a configuration) leaves the settings as given: the worker's protocol gate (worker_check) then holds or
    compares."""

    pin = (settings.run or {}).get("paired")
    if not pin or (settings.run or {}).get("paired_final"):
        return settings
    run_dir = Path(str(pin)).parent
    saved, problems = authenticate(run_dir, expected=(settings.run or {}).get("protocol_digest"))
    if problems or not isinstance((saved or {}).get("configuration"), dict):
        return settings
    raw = copy.deepcopy(saved["configuration"])
    for path, value in _worker_items(sets):
        table = raw
        for part in path[:-1]:
            table = table.setdefault(part, {}) if isinstance(table.get(part, {}), dict) else table
        table[path[-1]] = value
    frozen = config.load(overrides={config.FROZEN: raw})
    frozen.root = settings.root
    frozen.extra["protocol_applied"] = saved.get("digest")
    return frozen


def worker_check(run_dir: Path, settings, problem) -> dict:
    """The protocol gate of a paired track's phase (plan task 8: carried through the workers, authenticated before
    use): the protocol authenticated against launch.json, pin.json, budget.json and the worker's own run.protocol_digest
    (track_sets), then the worker's effective protocol (its settings resolved with the current code and problem key,
    the per-track keys left out) compared with the frozen one. Any integrity problem or difference holds the phase:
    {"held", "digest", "integrity", "differences", "why"}. A demonstrably legacy run (no protocol anywhere) passes,
    labelled "legacy"."""
    run_dir = Path(run_dir)
    expected = (settings.run or {}).get("protocol_digest")
    saved, problems = authenticate(run_dir, expected=expected)
    if (saved or {}).get("dispatch_version") and not problems:
        grant = _read(run_dir / BUDGET) or {}
        track = (grant.get("tracks") or {}).get(settings.track)
        if not expected or not track or grant.get("hold"):
            problems.append("no authenticated grant for this worker")
        elif (settings.run.get("deadline_at") != rounds.clock(run_dir, grant)["tracks_deadline"]
              or settings.budget.get("calls") != track.get("calls")):
            problems.append("worker deadline or call limits differ from the dispatched budget")
    out = {"time": _now(), "digest": (saved or {}).get("digest"), "integrity": list(problems), "differences": [],
           "held": bool(problems)}
    if problems:
        out["why"] = "the protocol frozen at launch cannot be authenticated: " + "; ".join(problems)
        return out
    if saved is None:
        out["legacy"] = True
        out["why"] = "no protocol anywhere: a run demonstrably older than protocol freezing (legacy)"
        return out
    now = resolved_protocol(settings, problem)
    keep = {k: v for k, v in now.items() if k != "configuration"}
    if isinstance(saved.get("configuration"), dict):
        mine = config.configuration((settings.extra or {}).get("sections"), leave_out=WORKER_KEYS)
        theirs = config.configuration(saved["configuration"], leave_out=WORKER_KEYS)
        keep["configuration"] = mine
        frozen = saved | {"configuration": theirs}
    else:
        frozen = saved
    out["differences"] = config.protocol_differences(frozen, _comparable(saved, keep))
    if out["differences"]:
        out["held"] = True
        shown = "; ".join(f"{d['path']}: {str(d['launch'])[:60]} -> {str(d['now'])[:60]}" for d in out["differences"][:8])
        out["why"] = f"this worker does not run under the protocol frozen at launch ({shown})"
    else:
        out["why"] = f"protocol {str(saved.get('digest'))[:12]} authenticated; the worker runs under it"
    return out


# ------------------------------------------------------------------------------------------- budget


def _limits(problem) -> list[int]:
    return [c.time_limit for c in problem.public] or [60]


RETRY_SHARE = 0.25  # rows assumed re-measured per allowed retry ([selection] retries: host sleep, an unavailable runner)
REVIEW_S = 300.0  # the model reviews of the final step (the winner's C5 review and its re-asks), per reviewing model
DOCKER_START_S = 30.0  # container start-up per case replayed in Docker
KIT_REGRESSIONS = 4  # estimate at launch of the tracks' own required regressions (unknown until their kits exist)
REDUCTION_RULE = (
    "declared at launch (budget.json): when the time left cannot hold the common comparison and C5, the shortlist is "
    "reduced BEFORE any validation case runs: the nominee with the smallest development gain leaves first (ties: the "
    "smaller development runtime margin), down to one nominee; then the archived candidates awaiting qualification, "
    "the most recently imported first, then the qualified and eligible historical versions, the longest-eligible "
    "first; the control never; when the control and one challenger still do not fit, the comparison is held (its "
    "suites stay unopened for the next comparison). The guaranteed fallback chain is separate: with no eligible "
    "incumbent its own [fallback] reserve_minutes is kept out of the comparison's time. The historical versions are "
    "those of the batch the budget plan admitted before dispatch (issue 13: budget.json plan.historical, the "
    "rotation) and those the admission rule admits at finalize from spare time (budget.json admission_rule); every "
    "other one is deferred unrun and carried forward. The need is the calibrated one when the budget declared a "
    "calibration (budget.json calibration), never above the pessimistic model; when the pinned incumbent was "
    "suspended (at its qualification or during the run), the need also counts its one non-competing reference run on "
    "the scored cases with the same repeats and retries, at the cost 5b checks before it runs (reference_cost; "
    "paired.json time_check reference)")


def _cap(value, count: int) -> int:
    """[run] docker_stress / docker_regressions: "all" (or absent) -> count, a number -> at most that many."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, min(count, int(value)))
    return count


def review_seconds(settings) -> float:
    """The final step's model reviews: one approving model, or both in a combined run (fora.changes.approve_mixed)."""
    return REVIEW_S * (len(config.SIDES) if combined.enabled(settings) else 1)


def c5_seconds(settings, *, limit: float, public: int, final: int, regressions: int, workers: int) -> dict:
    """C5 of one winner: its public cases, the fresh final suite and every required regression natively, and the
    same cases replayed in the official Docker image (each with its limit plus the container start-up)."""
    native = (public + final + regressions) * (float(limit) + 5.0) / max(1, workers)
    replayed = 0
    if settings.run.get("docker", True):
        replayed = public + _cap(settings.run.get("docker_stress", "all"), final) \
            + _cap(settings.run.get("docker_regressions", "all"), regressions)
    return {"native_s": round(native, 1), "docker_s": round(replayed * (float(limit) + DOCKER_START_S), 1),
            "docker_cases": replayed}


def comparison_seconds(per_case: list[float], *, cases: int, repeat_cases: int, policy, workers: int) -> dict:
    """The common comparison: every contender on every case, the repeat subset `repeats` more times, and the
    retries of unmeasured rows (RETRY_SHARE of the rows per allowed retry)."""
    first = sum(cases * p for p in per_case) / max(1, workers)
    repeats = sum(policy.repeats * repeat_cases * p for p in per_case) / max(1, workers)
    retries = RETRY_SHARE * policy.retries * (first + repeats)
    return {"comparison_s": round(first, 1), "repeats_s": round(repeats, 1), "retries_s": round(retries, 1)}


def per_case_seconds(limit: float, measured: float | None, *, factor: float = 3.0) -> float:
    """One run of one case: its limit plus start-up, or `factor` x the measured seconds when that is smaller."""
    return (float(limit) if measured is None else min(float(limit), factor * float(measured) + 2.0)) + 5.0


def final_estimate(settings, problem, *, contenders: int = 5, measured: float | None = None, regressions: int = 0,
                   historical: int = 0) -> dict:
    """Seconds the common comparison and C5 need, fixed before search: `contenders` solvers (every possible nominee,
    the control and the `historical` eligible versions of the registry) on the scored suites of both tracks (their
    [data] knob counts) and the gates (public, the kits' tiny and regression cases, the registry's `regressions`), the
    repeat subset `repeats` more times, the retries, then C5 of one winner natively and in Docker with every required
    regression. A case costs its limit plus start-up, or 3 x `measured` seconds (the incumbent's slowest public run)
    plus start-up when that is smaller."""
    data = settings.data or {}
    workers = max(1, int(settings.run.get("workers", 2)))
    limit = max(_limits(problem))
    per = per_case_seconds(limit, measured)
    n_val = 2 * max(int((data.get("suites") or {}).get("validation_min", 3)), len(data.get("validation") or []))
    n_adv = 2 * max(int((data.get("suites") or {}).get("adversarial_min", 2)), len(data.get("adversarial_validation") or []))
    gates = len(problem.public) + 2 * (int(data.get("tiny_cases", 4)) + 2) + int(regressions)
    policy = selection.Policy.from_settings(settings)
    repeat_cases = 2 + policy.repeat_cases  # one difficult case per group, plus repeat_cases
    parts = comparison_seconds([per] * contenders, cases=n_val + n_adv + gates, repeat_cases=repeat_cases,
                               policy=policy, workers=workers)
    final = int((data.get("suites") or {}).get("final_min", 2)) + int((data.get("suites") or {}).get("final_typical", 1))
    c5 = c5_seconds(settings, limit=limit, public=len(problem.public), final=final,
                    regressions=int(regressions) + KIT_REGRESSIONS, workers=workers)
    reviews = review_seconds(settings)
    total = sum(parts.values()) + c5["native_s"] + c5["docker_s"] + reviews
    return {"seconds": round(total, 1), "contenders": contenders, "historical": historical,
            "scored_cases": n_val + n_adv, "gate_cases": gates, "registry_regressions": int(regressions),
            "per_case_s": round(per, 1), **parts, "c5_s": round(c5["native_s"] + c5["docker_s"], 1),
            "c5_docker_s": c5["docker_s"], "reviews_s": reviews, "retries": policy.retries,
            "docker": bool(settings.run.get("docker", True))}


def final_need(labels: list[str], *, seconds: dict, settings, problem, cases: int, repeat_cases: int, regressions: int,
               policy, workers: int, calibration: dict | None = None, reference_cases: int = 0,
               reference_seconds: float | None = None) -> float:
    """What the common comparison of `labels` and the winner's C5 need NOW (finalize): each contender's measured
    development time (1.5 x its slowest run, else its limit), the actual case counts, repeats, retries, C5 natively
    and in Docker with every required regression, and the review allowance. The same model as final_estimate.

    `reference_cases` (REFERENCE_RULE): a pinned incumbent suspended during the run is measured as a NON-competing
    reference on the comparison's scored cases only, with the same repeats (the repeat subset) and retries: one more
    run of `reference_cases` cases at its own cost (`reference_seconds`, the pin's slowest public run, else the
    limit). 0: no reference.

    With the `calibration` the budget declared at launch (budget.json "calibration", used): the same rule as the
    reserve (calibrated_seconds): the factor x the measured seconds per case run x the ACTUAL case runs (each
    contender: cases + repeats x repeat cases; the reference: its scored cases + repeats x repeat cases), plus C5
    (measured x the factor, else this model's C5 and review), never above this model. No setup term: the suites are
    already open when the time check runs."""
    limit = max(_limits(problem))
    data = settings.data or {}
    per = [per_case_seconds(limit, seconds.get(label), factor=1.5) for label in labels]
    parts = comparison_seconds(per, cases=cases, repeat_cases=repeat_cases, policy=policy, workers=workers)
    reference = 0.0
    if reference_cases > 0:  # the same cost the reference is admitted at and run against (reference_cost)
        reference = reference_cost(settings, problem, measured=reference_seconds, scored=reference_cases,
                                   repeat_cases=repeat_cases, regressions=regressions, policy=policy, workers=workers,
                                   calibration=calibration)["reference_s"]
    final = int((data.get("suites") or {}).get("final_min", 2)) + int((data.get("suites") or {}).get("final_typical", 1))
    c5 = c5_seconds(settings, limit=limit, public=len(problem.public), final=final, regressions=regressions,
                    workers=workers)
    reviews = review_seconds(settings)
    model = sum(parts.values()) + c5["native_s"] + c5["docker_s"] + reviews
    if not (calibration or {}).get("used"):
        return model + reference
    found = calibrated_seconds(calibration, contenders=len(labels), case_runs=cases + policy.repeats * repeat_cases,
                               c5_model_s=c5["native_s"] + c5["docker_s"] + reviews, setup=False)
    return min(model, found["seconds"]) + reference


REFERENCE_RULE = (
    "a pinned incumbent suspended at its qualification or during the run (no longer eligible at finalize) is measured "
    "as a non-competing reference on the comparison's scored cases only (ordinary and adversarial validation), with "
    "the same repeats and retries; ONE cost model (reference_cost, calibrated like the comparison when the budget "
    "declared a calibration) counts it at the time check (final_need reference_cases) only while it fits without "
    "reducing the comparison, and decides before it runs whether it still fits beside the winner's C5 "
    "and the [fallback] reserve: it never takes C5's time. When it cannot run (insufficient time, or pinned bytes "
    "missing or changed) the reason is recorded and its comparison marked unavailable (paired.json reference "
    "comparison \"unavailable\"); it never competes, is never reduced and never gates publication")


# Calibration (21-22 December review): the model above assumes every case runs to its limit (or 1.5-3 x a slowest
# run) plus start-up, 25% retries and C5 with full Docker replay; the paired runs of 22 December reserved 7496-8349 s
# of 12000 s while their final steps used 711-1143 s, leaving the tracks no time for A3/A4. The plan therefore scales
# what the problem's own finalize steps MEASURED, with a safety factor, and keeps the model as the ceiling and as the
# rule when nothing was measured.
CALIBRATION_FACTOR = 1.5  # [paired] calibration_factor: the safety factor on measured finalize time (at least 1)
CALIBRATION_RUNS = 5  # [paired] calibration_runs: the most recent measured finalize steps of the problem used (0: off)
TIMING = "timing"  # paired.json "timing" (timing_record): this finalize step's measured time, a later plan's source
TIMING_VERSION = 1
CALIBRATION_RULE = (
    "declared at launch (budget.json calibration): the common comparison's time is calibrated from the most recent "
    "MEASURED finalize steps of the same problem ([paired] calibration_runs, the sibling runs' final/paired.json, the "
    "most recent first) under the same registry key (specification with its time limits, checker, environment) and the "
    "same time limits; a step counts only when its comparison measured a contender. Per sample: its comparison seconds "
    "(paired.json timing; a record without that block counts its WHOLE final step: suite draws, C5 and the fallback "
    "chain included) x its workers / this run's workers / (contenders x case runs per contender). Calibrated: the "
    "largest seconds per case run, the largest case-run count, the largest setup (finalize's start to the end of the "
    "time check: suites opened or drawn), and the largest measured C5 step (C5 or a republish, with the fallback chain "
    "when both ran) under the same Docker setting. Estimate = factor x (setup + contenders x seconds per case run x "
    "case runs + measured C5), and, while no C5 was ever measured, plus the pessimistic model's C5 (every case to its "
    "limit, Docker replay of every required regression) and review allowance unscaled; never above the pessimistic "
    "model (final_estimate). Reserve = max(final_minutes, that estimate for the planned contenders), plus the "
    "[fallback] reserve when there is no eligible control. At finalize the time check uses the same calibration with "
    "the actual case runs and no setup (final_need). No measured step: the pessimistic model alone")


def _repeat_count(items) -> int:
    """How many repeat cases a recorded policy lists (selection.alias shows the sealed ones as one count)."""
    count = 0
    for item in items or []:
        found = re.fullmatch(r"(\d+) sealed case\(s\)", str(item))
        count += int(found.group(1)) if found else 1
    return count


def timing_record(record: dict, *, problem, settings, key: dict, started: float, decision: dict | None,
                  ended: float | None = None) -> dict:
    """paired.json "timing" (TIMING_VERSION): what this finalize step measured, the calibration source of the
    problem's later plans (calibrate). Times in seconds:
      setup_s       finalize's start to the end of the time check (the tracks' records, the shortlist, the suites
                    opened or drawn fresh, the time check and its admissions);
      comparison_s  from there to the decision record (`decision`["time"]: the common comparison with its repeats and
                    retries, the rotation and the archived candidates' settlement); 0 when it held or had no contender;
      after_s       the rest (C5 or a republish, the fallback chain, the records);
      c5_s          after_s when C5 ran (paired.json "release"), else None.
    "measured": the contenders the decision measured (state decision "measured"; 0: no calibration sample);
    "case_runs": per contender, the cases plus the repeat runs (time_check "case_runs")."""
    ended = time.time() if ended is None else ended
    check = record.get("time_check") or {}
    at, decided = check.get("at"), (decision or {}).get("time")
    ran = bool(record.get("contenders")) and not check.get("held") and at is not None and decided is not None
    since = float(decided) if ran else float(at if at is not None else started)
    c5 = record.get("release") is not None
    return {"version": TIMING_VERSION, "key_id": registry.key_id(key),
            "limits": {c.name: int(c.time_limit) for c in problem.public},
            "workers": max(1, int(settings.run.get("workers", 2))), "docker": bool(settings.run.get("docker", True)),
            "contenders": len(record.get("contenders") or []),
            "measured": len((decision or {}).get("measured") or []) if ran else 0,
            "case_runs": check.get("case_runs"),
            "setup_s": round(float(at) - started, 3) if at is not None else None,
            "comparison_s": round(max(0.0, float(decided) - float(at)), 3) if ran else 0.0,
            "after_s": round(max(0.0, ended - since), 3), "c5": c5,
            "c5_s": round(max(0.0, ended - since), 3) if c5 else None, "total_s": round(ended - started, 3)}


def timing_sample(run_dir: Path) -> tuple[dict | None, str | None]:
    """One past finalize step of `run_dir` as a calibration sample, or (None, why not).
    Sample: {"time", "source", "key_id", "limits", "workers", "docker", "contenders", "case_runs", "comparison_s",
    "setup_s", "c5_s"}. A record with a "timing" block (timing_record) gives its measured parts; an older record its
    whole final step (budget.final_used_s) as the comparison (conservative: suite draws, C5 and the fallback chain
    included), with the case counts it recorded (evidence.cases, policy) and the registry key, time limits and workers
    of the run's protocol.json (else pin.json's key). Only a step whose comparison measured a contender counts."""
    record = _read(Path(run_dir) / FINAL / RECORD, None)
    if not isinstance(record, dict):
        return None, "no readable final/paired.json"
    timing = record.get(TIMING)
    if isinstance(timing, dict) and timing.get("version") == TIMING_VERSION:
        if not timing.get("measured") or not float(timing.get("comparison_s") or 0) > 0 or not timing.get("case_runs"):
            return None, "its common comparison measured no contender (held, empty or unmeasured)"
        return {"time": record.get("time"), "source": "measured (paired.json timing)", "key_id": timing.get("key_id"),
                "limits": timing.get("limits"), "workers": max(1, int(timing.get("workers") or 1)),
                "docker": timing.get("docker"), "contenders": int(timing["measured"]),
                "case_runs": int(timing["case_runs"]), "comparison_s": float(timing["comparison_s"]),
                "setup_s": float(timing.get("setup_s") or 0.0), "c5_s": timing.get("c5_s")}, None
    check = record.get("time_check") or {}
    rows = [r for r in record.get("head_to_head") or [] if isinstance(r, dict)]
    if check.get("held") or not record.get("contenders") or not any(r.get("Q") is not None for r in rows):
        return None, "its common comparison measured no contender (held, empty or unmeasured)"
    used = (record.get("budget") or {}).get("final_used_s")
    cases = (record.get("evidence") or {}).get("cases") or {}
    try:
        count = sum(int(v) for v in (cases.get("scored") or {}).values()) + int(cases.get("gates") or 0)
    except (TypeError, ValueError):
        count = 0
    policy = record.get("policy") or {}
    runs = count + int(policy.get("repeats") or 0) * _repeat_count(policy.get("repeat_cases"))
    if not isinstance(used, (int, float)) or isinstance(used, bool) or used <= 0 or not count:
        return None, "no recorded final step seconds or case counts"
    protocol = _read(Path(run_dir) / PROTOCOL, {}) or {}
    limits = protocol.get("limits") or {}
    return {"time": record.get("time"), "source": "whole final step (an older paired.json without a timing block: "
                                                    "suite draws, C5 and the fallback chain counted as comparison)",
            "key_id": ((protocol.get("problem") or {}).get("key_id")
                       or (_read(Path(run_dir) / PIN, {}) or {}).get("key_id")),
            "limits": limits.get("time_limits"), "workers": max(1, int(limits.get("workers") or 2)),
            "docker": limits.get("docker"), "contenders": len(record["contenders"]), "case_runs": runs,
            "comparison_s": float(used), "setup_s": 0.0, "c5_s": None}, None


def calibrate(settings, problem, run_dir: Path, *, key: dict | None = None) -> dict:
    """The calibration of the comparison's time model (CALIBRATION_RULE), from the problem's sibling runs (the
    folders beside `run_dir`, itself excluded): budget.json "calibration". Read-only. Returns
    {"used", "why", "rule", "factor", "runs", "key_id", "workers", "docker", and when used: "per_case_run_s",
     "case_runs", "per_contender_s", "setup_s", "c5_s", "sources": [one row per sample, the most recent first],
     "skipped": [{"run", "why"}]}. Deterministic for a given set of records."""
    cfg = settings.paired
    runs = int(cfg.get("calibration_runs", CALIBRATION_RUNS))
    factor = max(1.0, float(cfg.get("calibration_factor", CALIBRATION_FACTOR)))
    workers = max(1, int(settings.run.get("workers", 2)))
    docker = bool(settings.run.get("docker", True))
    key = key if key is not None else registry.key_of(problem, settings)
    key_id = registry.key_id(key)
    limits = {c.name: int(c.time_limit) for c in problem.public}
    out: dict = {"used": False, "rule": CALIBRATION_RULE, "factor": factor, "runs": runs, "key_id": key_id,
                 "workers": workers, "docker": docker, "sources": [], "skipped": []}
    if runs <= 0:
        out["why"] = "calibration off ([paired] calibration_runs = 0): the pessimistic model"
        return out
    run_dir = Path(run_dir)
    folder = run_dir.parent
    found = []
    for sibling in sorted(folder.iterdir()) if folder.is_dir() else []:
        if sibling.name == run_dir.name or not (sibling / FINAL / RECORD).is_file():
            continue
        sample, why = timing_sample(sibling)
        if sample is not None and sample.get("key_id") != key_id:
            sample, why = None, f"another registry key ({sample.get('key_id')}, now {key_id})"
        elif sample is not None and sample.get("limits") is not None and sample["limits"] != limits:
            sample, why = None, f"other time limits ({sample['limits']}, now {limits})"
        if sample is None:
            out["skipped"].append({"run": f"{problem.slug}/{sibling.name}", "why": why})
            continue
        found.append(sample | {"run": f"{problem.slug}/{sibling.name}"})
    found.sort(key=lambda s: (float(s.get("time") or 0.0), s["run"]), reverse=True)  # the most recent first
    samples = found[:runs]
    if not samples:
        out["why"] = ("no measured finalize step of this problem under the same registry key and time limits: the "
                      "pessimistic model")
        return out
    for s in samples:
        s["per_contender_s"] = round(s["comparison_s"] * s["workers"] / workers / s["contenders"], 1)
        s["per_case_run_s"] = round(s["comparison_s"] * s["workers"] / workers / (s["contenders"] * s["case_runs"]), 6)
    per_run = max(s["per_case_run_s"] for s in samples)
    case_runs = max(s["case_runs"] for s in samples)
    c5 = [float(s["c5_s"]) for s in samples if s.get("c5_s") is not None and s.get("docker") == docker]
    out.update(used=True, why=f"{len(samples)} measured finalize step(s) of this problem",
               per_case_run_s=per_run, case_runs=case_runs, per_contender_s=round(per_run * case_runs, 1),
               setup_s=max(s["setup_s"] for s in samples), c5_s=max(c5) if c5 else None,
               c5_source="measured" if c5 else "the pessimistic model (no C5 measured under this Docker setting)",
               sources=[{k: s.get(k) for k in ("run", "source", "contenders", "case_runs", "workers", "comparison_s",
                                               "setup_s", "c5_s", "per_contender_s", "per_case_run_s")}
                        for s in samples])
    return out


def calibrated_seconds(calibration: dict, *, contenders: int, case_runs: float, c5_model_s: float,
                       setup: bool = True, extra_runs: float = 0) -> dict:
    """CALIBRATION_RULE for `contenders` with `case_runs` per contender: factor x (setup + contenders x seconds per
    case run x case runs + measured C5), plus `c5_model_s` (the model's C5 and review) unscaled while no C5 was
    measured. `setup`: the plan counts the finalize setup; the time check (suites already open) does not.
    `extra_runs`: case runs outside the contenders' (a suspended pin's reference, REFERENCE_RULE)."""
    factor = float(calibration["factor"])
    comparison = (contenders * float(case_runs) + float(extra_runs)) * float(calibration["per_case_run_s"])
    before = float(calibration.get("setup_s") or 0.0) if setup else 0.0
    measured_c5 = calibration.get("c5_s")
    c5 = factor * float(measured_c5) if measured_c5 is not None else float(c5_model_s)
    return {"seconds": round(factor * (before + comparison) + c5, 1), "comparison_s": round(factor * comparison, 1),
            "setup_s": round(factor * before, 1), "c5_s": round(c5, 1),
            "c5": "measured x factor" if measured_c5 is not None else "the pessimistic model"}


def calibrated_estimate(found: dict, calibration: dict | None) -> dict:
    """final_estimate's dict under the calibration (budget.json): "seconds" becomes min(the model, the calibrated
    estimate for its contenders), with "pessimistic_s" and "calibrated_s" kept for the record. Unchanged without a
    used calibration."""
    if not (calibration or {}).get("used"):
        return found
    c5_model = float(found.get("c5_s") or 0.0) + float(found.get("reviews_s") or 0.0)
    calibrated = calibrated_seconds(calibration, contenders=int(found["contenders"]),
                                    case_runs=float(calibration["case_runs"]), c5_model_s=c5_model)
    return found | {"seconds": round(min(float(found["seconds"]), calibrated["seconds"]), 1),
                    "pessimistic_s": found["seconds"], "calibrated_s": calibrated["seconds"],
                    "calibrated_parts": {k: v for k, v in calibrated.items() if k != "seconds"}}


DEV_MIN_MINUTES = 60.0  # [paired] dev_min_minutes: the tracks' window the plan protects (issue 13)
PLAN_HISTORICAL = 1  # [paired] plan_historical: the historical versions the launch plan reserves for (rotation order);
#                      every other one is admitted at finalize from spare time (ADMISSION_RULE) or carried forward
DEFERRED = "deferred.json"  # <registry>/<slug>/<key id>/deferred.json: historical hashes left out, carried forward
ROTATION = ("the registry's historical versions (eligible, qualified and archived ones awaiting qualification, each once) "
            "are taken least recently compared first: never compared before compared, the longest-deferred first among "
            "those never compared, ties in the registry's own listing order (registry.contenders: the most recently "
            "eligible first, then qualified, then awaiting archived ones, the earliest first; deferred.json in the key's "
            "registry folder keeps the comparison and "
            "deferral serials); the launch plan reserves for the first ones, at most [paired] plan_historical "
            "(default 1) and only while the tracks keep [paired] dev_min_minutes; the rest are deferred and recorded, "
            "admitted at finalize in this same order while the time the tracks left suffices (the admission rule), "
            "else taken first by the next run")


def deferred_record(settings, key: dict) -> dict:
    """The key's rotation record (issue 13), <registry>/<slug>/<key id>/deferred.json:
    {"version": 1, "problem", "key_id", "serial", "updated",
     "deferred": [{"sha256", "reason", "run" ("<slug>/<run id>"), "time", "since", "serial", "first_serial"}],
     "compared": {"<sha256>": {"run", "time", "serial"}}}
    "deferred": the hashes waiting for a comparison, the longest-waiting first ("since"/"first_serial": the first
    deferral; "reason", "run", "time": the latest). "compared": the last common comparison that measured each hash.
    Times are Unix seconds; serials order events without relying on the clock. Empty when there is none."""
    data = registry._read_json(registry.home(settings, key) / DEFERRED, {})
    return data if isinstance(data, dict) else {}


def rotation_order(record: dict, hashes: list[str]) -> list[str]:
    """`hashes` in rotation order (ROTATION): least recently compared first; among those never compared, the
    longest-deferred first; ties in the order given (the registry's listing, registry.contenders), then by SHA-256.
    Deterministic for a given registry and record."""
    compared = record.get("compared") or {}
    waiting = {e.get("sha256"): e for e in record.get("deferred") or [] if isinstance(e, dict)}

    listed = list(dict.fromkeys(hashes))
    place = {sha: k for k, sha in enumerate(listed)}

    def order(sha: str) -> tuple:
        done = compared.get(sha) or {}
        since = waiting.get(sha) or {}
        return (int(done.get("serial") or 0), int(since.get("first_serial") or since.get("serial") or 10 ** 12),
                place[sha], sha)

    return sorted(listed, key=order)


def note_rotation(settings, key: dict, *, run: str, compared=(), deferred: dict | None = None,
                  current: list[str] | None = None) -> dict:
    """Update the key's deferred.json under the key's lock (fora.registry.locked; never an eligibility change, so no
    token change): `compared` hashes get this comparison's stamp and leave the deferred list; `deferred` ({sha: reason})
    are added or updated (the first deferral kept as "since"); with `current` (every historical hash a plan saw), an
    entry no longer among them leaves the list (published, suspended or gone). Returns the record."""
    folder = registry.home(settings, key)
    with registry.locked(settings, key):
        data = deferred_record(settings, key)
        serial = int(data.get("serial") or 0)
        waiting = {e["sha256"]: e for e in data.get("deferred") or [] if isinstance(e, dict) and e.get("sha256")}
        done = dict(data.get("compared") or {})
        now = _now()
        for sha in compared:
            serial += 1
            done[sha] = {"run": run, "time": now, "serial": serial}
            waiting.pop(sha, None)
        for sha, reason in (deferred or {}).items():
            serial += 1
            before = waiting.get(sha) or {}
            waiting[sha] = {"sha256": sha, "reason": str(reason), "run": run, "time": now,
                            "since": before.get("since") or now, "first_serial": before.get("first_serial") or serial,
                            "serial": serial}
        if current is not None:
            waiting = {sha: e for sha, e in waiting.items() if sha in set(current)}
        data = {"version": 1, "problem": key["problem"], "key_id": registry.key_id(key), "serial": serial,
                "updated": now, "rotation": ROTATION,
                "deferred": sorted(waiting.values(), key=lambda e: (int(e.get("first_serial") or 0), e["sha256"])),
                "compared": done}
        registry._write_json(folder / DEFERRED, data)
    return data


DEFER_UNPLANNED = "not in this run's historical batch (the budget plan's rotation): never run here, taken first next time"
RECOVER_AUTHORS = True  # [paired] recover_authors: recover missing authorship from original evidence before the plan
ROUTE_RULE = (
    "plan task 9: before the plan reserves anything, each historical version gets ONE route "
    "(fora.dispositions.route): eligible, qualified, awaiting (an archived candidate whose authors are known), "
    "diagnostic-only (an archived candidate whose authors stay unknown after the recovery from original evidence, "
    "[paired] recover_authors: a comparison can measure it, never qualify it) or ineligible (unreadable bytes, a "
    "recomposition failing its exact-byte check). Only the first three take reserved slots, in rotation order; a "
    "diagnostic-only one is deferred with its reason and admitted at finalize from spare time after every other "
    "waiting version; an ineligible one is never offered")


def historical_routes(settings, key: dict, hashes: list[str], *, recover: bool = True) -> dict:
    """ROUTE_RULE for the historical versions a plan sees (plan task 9, bullet 1): {"routes": {sha: {"route",
    "why"}}, "recovered": [fora.dispositions.recover rows]}. Missing authorship is recovered from original evidence
    (the worktree's ledgers and runs, the record's sightings, the generating run) and attached BEFORE a scarce slot is
    given (`recover`; an authorship record never upgrades a verdict); what stays unknown is diagnostic-only, with
    what was searched."""
    from fora import dispositions

    view = registry.view(settings, key)
    qualified = {s for s, info in registry.contenders(settings, key) if info.get("status") == registry.QUALIFIED}
    routes = {sha: dispositions.route(settings, key, sha, view=view, qualified=qualified) for sha in hashes}
    unknown = [sha for sha, r in routes.items() if r["route"] == "diagnostic-only"]
    recovered = dispositions.recover(settings, key, unknown, apply=True) if unknown and recover else []
    for row in recovered:
        sha = row["sha256"]
        if row["status"] == "recovered":
            routes[sha] = dispositions.route(settings, key, sha, view=view, qualified=qualified)
        else:
            routes[sha] = dict(routes[sha], why=f"{routes[sha]['why']}; recovery: {row['why']}"[:900])
    if unknown and not recover:
        for sha in unknown:
            routes[sha] = dict(routes[sha], why=f"{routes[sha]['why']}; recovery off ([paired] recover_authors)")
    return {"routes": routes, "recovered": recovered}


def admission_order(budget: dict, record: dict, hashes: list[str]) -> list[str]:
    """The order finalize admits deferred historical versions in (ADMISSION_RULE): a repaired release the launch plan
    predeclared (REPAIR_RULE, budget.json plan "repaired") first, then ROTATION, except that a version the launch plan
    routed diagnostic-only or ineligible (ROUTE_RULE, plan "routes") comes after every other waiting one. A budget
    without these: ROTATION alone."""
    plan = budget.get("plan") or {}
    routes = plan.get("routes") or {}
    first = [sha for sha in (plan.get("repaired") or {}).get("hashes") or [] if sha in hashes]
    rest = [sha for sha in hashes if sha not in first]
    late = {sha for sha in rest if routes.get(sha) in ("diagnostic-only", "ineligible")}
    return first + rotation_order(record, [s for s in rest if s not in late]) + rotation_order(record, [s for s in rest
                                                                                                   if s in late])


PLAN_REPAIRED = 1  # [paired] plan_repaired: predeclared comparison slots for reproducibly repaired releases
REPAIR_RULE = (
    "plan task 9: a reproducibly repaired release candidate (fora.registry.repaired_release: the recomposition, "
    "derived again byte for byte from its original by the wrapper table and engine composition, of a version the "
    "registry once released, every one of whose recorded failures on the current regression suite is an answer over "
    "the size limit: the framework's serialization, nothing else) that no common comparison has measured yet gets a "
    "PREDECLARED comparison slot: at most [paired] plan_repaired per run, in rotation order, planned BEFORE the "
    "rotation's plan_historical slots, reduced only after them and admitted first at finalize. It is compared like "
    "every contender (the same gates, required replays and fresh suites, against the unchanged eligible control when "
    "there is one); once measured it rotates like any other version. Only a qualification, a win, C5 and the "
    "independent approval make it eligible: a recomposition alone never does")


def historical_plan(settings, key: dict, historical: list[str], rotation: dict, cfg: dict, *,
                    control: str | None = None) -> dict:
    """What the launch plan may reserve, from the historical versions in ROTATION order (plan task 9): ROUTE_RULE
    (historical_routes: diagnostic-only and ineligible versions are "held", never reserved) and REPAIR_RULE (the
    "priority" slots first). {"reservable": priority + the rest in rotation order, "priority", "held": {sha: route},
    "routes": {sha: route}, "recovered", "repaired": {sha: registry.repaired_release summary}, "error"?}. Records
    recovered authorship as attachments ([paired] recover_authors); nothing else is written. A combined run holds a
    version that finalize would skip against its `control` too (recorded_bar): it would keep a slot it can never use."""
    out: dict = {"reservable": list(historical), "priority": [], "held": {}, "routes": {}, "recovered": [],
                 "repaired": {}}
    if not historical:
        return out
    try:
        found = historical_routes(settings, key, historical, recover=bool(cfg.get("recover_authors", RECOVER_AUTHORS)))
        for sha, r in found["routes"].items() if combined.enabled(settings) else ():
            if r["route"] not in ("diagnostic-only", "ineligible") and (
                    bar := recorded_bar(settings, key, sha, control)):
                found["routes"][sha] = {"route": "ineligible", "why": bar}
    except Exception as error:  # noqa: BLE001 - unreadable evidence: every version keeps its rotation place
        return out | {"error": f"{type(error).__name__}: {error}"}
    out["routes"], out["recovered"] = found["routes"], found["recovered"]
    out["held"] = {sha: r for sha, r in found["routes"].items() if r["route"] in ("diagnostic-only", "ineligible")}
    compared = rotation.get("compared") or {}
    slots = max(0, int(cfg.get("plan_repaired", PLAN_REPAIRED)))
    for sha in historical:
        if len(out["priority"]) >= slots:
            break
        if (found["routes"].get(sha) or {}).get("route") != "awaiting" or sha in compared:
            continue
        check = registry.repaired_release(settings, key, sha)
        if check["repaired"]:
            out["priority"].append(sha)
            out["repaired"][sha] = {k: check.get(k) for k in ("original", "released", "failures", "exact", "why")}
    out["reservable"] = out["priority"] + [sha for sha in historical
                                           if sha not in out["held"] and sha not in out["priority"]]
    return out
ADMISSION_RULE = (
    "declared at launch (budget.json admission_rule; reviewer P0 of 22 December: a plan fixed before dispatch could "
    "leave every historical version out while the comparison had hours to spare). The launch plan reserves for at "
    "most [paired] plan_historical historical versions (the rotation's first; the tracks get the rest of the time). "
    "At finalize, BEFORE any validation "
    "case runs, when the planned shortlist fits the time left without any reduction, the unused nominee slots and the "
    "spare time go to the historical versions the plan deferred (eligible, qualified and archived ones awaiting "
    "qualification; never a suspended hash, a duplicate of a contender or one with a recorded failure). They are taken "
    "in rotation order (the key's deferred.json: least recently compared first; among never-compared ones the "
    "longest-deferred first; ties in the registry's listing order), one at a time; each is admitted only when the "
    "comparison and C5 including it (final_need, calibrated as the reserve was) fit the time left, minus the "
    "[fallback] reserve when there is no eligible control; the first that does not fit ends the admissions (no later "
    "hash overtakes it); one whose bytes cannot be read is skipped with its reason. An admitted version joins exactly "
    "as a planned one (hist/ or arch/ label, the same gates, qualification, rotation stamp and republication) and is "
    "listed in paired.json time_check.admitted; the others stay deferred and are carried forward")


def measured_by(decision: dict) -> set[str]:
    """The contenders a comparison decision actually MEASURED: at least one row of theirs, in any attempt, that is a
    measurement (selection.measured). A decision that held before running anything measured none."""
    reports = decision.get("observed") or decision.get("runs") or {}
    return {name for name, reps in reports.items()
            if any(selection.measured(r) for rep in reps or [] for r in rep.results)}


def rotate_after(settings, key: dict, run: str, historical: dict, contenders: list[str], *, ran: bool,
                 reductions: list[dict], unplanned: dict, decision: dict, duplicates: dict | None = None) -> dict:
    """After the common comparison (issue 13): the historical versions the decision actually measured (measured_by)
    are stamped as compared (they move to the back of the rotation), and so is one whose exact bytes a measured
    contender carried (`duplicates`: {sha: that contender's name}; plan task 9: a duplicate never keeps its place at
    the front by being measured under another name); those left out (not in the plan's batch, dropped
    by the declared time rule, every one when the comparison holds for time, and every one it did not measure, e.g.
    when it held for too few validation cases before anything ran) are deferred, with the reason, and carried forward.
    Never fatal."""
    measured = measured_by(decision) if ran else set()
    compared = [historical[n]["sha256"] for n in contenders if n in historical and n in measured]
    compared += [sha for sha, name in (duplicates or {}).items() if name in measured and sha not in compared]
    deferred = dict(unplanned)
    for row in reductions:
        if row.get("dropped") in historical:
            deferred[historical[row["dropped"]]["sha256"]] = "dropped by the declared time rule before validation opened"
    if not ran:
        deferred |= {historical[n]["sha256"]: "the comparison held for time: nothing ran" for n in contenders
                     if n in historical}
    else:
        counts = (decision.get("plan") or {}).get("counts") or {}
        why = ((f"held: insufficient validation cases ({counts.get('ordinary', 0)} ordinary, "
                f"{counts.get('adversarial', 0)} adversarial with a verified reference); not measured")
               if (decision.get("plan") or {}).get("hold") else
               "the comparison judged none of its answers (every row unmeasured: infrastructure); not measured")
        deferred |= {historical[n]["sha256"]: why for n in contenders if n in historical and n not in measured}
    out = {"compared": compared, "deferred": [{"sha256": sha, "reason": why} for sha, why in deferred.items()]}
    if compared or deferred:
        try:
            note_rotation(settings, key, run=run, compared=compared, deferred=deferred)
        except Exception as error:  # noqa: BLE001 - the record is advisory; the comparison stands
            out["error"] = f"{type(error).__name__}: {error}"
    return out


def replayable(pin: dict) -> bool:
    """Whether the pinned bytes can stand as the control: editable, qualified, or the protected champion. A champion
    that fails a saved generated case is still the solver to beat (docs/PROTECTION.md); a public failure suspends it."""
    return bool(pin.get("editable") or pin.get("qualified") or pin.get("protected"))


def starting_points(settings, pin: dict, suspended: dict | None = None) -> dict:
    """What a paired run can actually develop and compare (issue 13), fixed before dispatch: each track's starting
    points ("lines") and whether the pin is an ELIGIBLE control. No incumbent, or a suspended pin (in pin.json or in the
    registry now): the fresh start only, no control (the guaranteed chain's reserve applies). An editable pin: its copy
    and the fresh start, the pinned bytes as the control. A pin without editable source: a replay control only when it
    qualified; its line exists only through A2's migration into a NEW candidate ([paired] migrate)."""
    sha = pin.get("sha256")
    if not sha:
        return {"lines": ["fresh"], "control": 0, "why": pin.get("why") or "no eligible incumbent: the fresh start only"}
    if pin.get("suspended") or sha in (suspended or {}):
        return {"lines": ["fresh"], "control": 0,
                "why": f"the pinned incumbent {sha[:12]} is suspended (a confirmed failure): no control and no copy to "
                       "develop; the fresh start only"}
    if combined.discovery(settings):
        return {"lines": ["fresh"], "control": int(replayable(pin)),
                "why": "independent discovery builds from the formulation and only compares eligible pins"}
    if pin.get("editable"):
        return {"lines": list(LINES), "control": 1,
                "why": f"the pinned incumbent {sha[:12]} is the control; its editable copy and the fresh start are developed"}
    control = int(replayable(pin))
    migrate = bool(settings.paired.get("migrate", True))
    return {"lines": list(LINES) if migrate else ["fresh"], "control": control,
            "why": (f"the pinned incumbent {sha[:12]} has no editable source: "
                    + ("a replay control" if control else "not qualified as a replay control (no control)")
                    + ("; A2 may migrate it into a new candidate (a second starting point)" if migrate
                       else "; migration off: the fresh start only"))}


PREPARE_EVENTS = (("A1", "formulation"), ("schedule", "fresh build bounded"))  # the end of the shared preparation
BUILD_EVENT = ("C2", "baseline frozen")  # the end of the fresh build


def observe_track_work(settings, problem, run_dir: Path, *, key: dict | None = None) -> dict:
    """The shared preparation and the fresh build as the problem's recent runs MEASURED them under the same registry
    key (fora.track_lines.WORK_RULE; read-only): in each sibling run's track (and a standalone run's) state.json
    history, the seconds from the baseline phase's start to the end of the preparation (A1's formulation, or the
    fresh-build boundary) and from there to the C2 baseline freeze. The [paired] calibration_runs most recent runs
    count; the largest of each wins (conservative). Returns {"prepare_s", "build_s" (None when not observed),
    "sources": [{"run", "track", "prepare_s", "build_s"}], "why"}."""
    cfg = settings.paired
    runs = max(0, int(cfg.get("calibration_runs", CALIBRATION_RUNS)))
    out: dict = {"prepare_s": None, "build_s": None, "sources": [], "runs": runs}
    try:
        key_id = registry.key_id(key if key is not None else registry.key_of(problem, settings))
    except Exception as error:  # noqa: BLE001 - no key: nothing comparable
        out["why"] = f"no registry key ({type(error).__name__}): nothing observed"
        return out
    run_dir = Path(run_dir)
    folder = run_dir.parent
    found = []
    for sibling in sorted(folder.iterdir()) if folder.is_dir() and runs > 0 else []:
        if sibling.name == run_dir.name or not sibling.is_dir():
            continue
        marker = _read(sibling / PIN, None) or (_read(sibling / PROTOCOL, None) or {}).get("problem") or {}
        if not isinstance(marker, dict) or marker.get("key_id") != key_id:
            continue
        for state_path in sorted(sibling.glob("*/state.json")):
            state = _read(state_path, None)
            history = [e for e in (state or {}).get("history") or [] if isinstance(e, dict)
                       and isinstance(e.get("time"), (int, float))] if isinstance(state, dict) else []
            start = next((e["time"] for e in history if (e.get("stage"), e.get("event")) == ("baseline", "start")), None)
            if start is None:
                continue
            prepared = next((e["time"] for e in history if e.get("phase") == "baseline"
                             and (e.get("stage"), e.get("event")) in PREPARE_EVENTS and e["time"] >= start), None)
            built = next((e["time"] for e in history if (e.get("stage"), e.get("event")) == BUILD_EVENT
                          and prepared is not None and e["time"] >= prepared), None)
            if prepared is None:
                continue
            found.append({"run": f"{problem.slug}/{sibling.name}", "track": state_path.parent.name, "time": start,
                          "prepare_s": round(prepared - start, 1),
                          "build_s": None if built is None else round(built - prepared, 1)})
    recent = sorted({f["run"] for f in found}, key=lambda r: max(f["time"] for f in found if f["run"] == r),
                    reverse=True)[:runs]
    used = [f for f in found if f["run"] in recent]
    builds = [f["build_s"] for f in used if f["build_s"] is not None]
    out.update(prepare_s=max((f["prepare_s"] for f in used), default=None), build_s=max(builds, default=None),
               sources=[{k: f[k] for k in ("run", "track", "prepare_s", "build_s")} for f in used],
               why=(f"{len(used)} track(s) of {len(recent)} recent run(s) under the same registry key" if used else
                    "no earlier run of this problem under the same registry key recorded its preparation"))
    return out


def hybrid_on(settings) -> bool:
    """[strategy] hybrid is on (plan task 13: HR and the development ablation are planned); False for malformed
    settings (the run start refuses them)."""
    try:
        from fora import strategy as strategies

        return bool(strategies.settings(settings)["hybrid"])
    except Exception:  # noqa: BLE001
        return False


def track_work(settings, problem, pin: dict, start: dict, *, measured: float | None, regressions: int,
               observed: dict, level: str) -> dict:
    """fora.track_lines.work_plan for a paired run's track at launch (WORK_RULE), on what is known before dispatch:
    the public limits, [data] train (plus the scale ladder's medium and large tiers and its regression sizes when the
    gate is on), [data] tiny_cases at the tiny limit, the registry's required regressions (also the blocking checks),
    [data] stress (the sealed C2 set), the incumbent's observed public seconds, whether A4 can apply to the pinned
    candidate, the observed preparation and build (observe_track_work) or [paired] prepare_minutes / build_minutes,
    A6's loop at [data.adversary] minutes, and A2's migration C2 for a pin without editable source."""
    from fora.agents import a5_checker, a6_adversary

    data = settings.data or {}
    cfg = settings.paired
    limits = _limits(problem)
    top = max(limits)
    tiny = max(1, min([int(data.get("tiny_time_limit", a5_checker.TINY_TIME_LIMIT)), *limits]))
    train = len(data.get("train") or [])
    if data.get("scale", True) and int(data.get("gate", 0) or 0) > 0:
        train += 2 + min(int(data.get("scale_regression", 2) or 0), int(regressions))
    dev = [*limits, *([top] * train), *([tiny] * int(data.get("tiny_cases", 4))), *([top] * int(regressions))]
    sealed = [top] * len(data.get("stress") or [])
    checks = [top] * int(regressions)
    workers = max(1, int(settings.run.get("workers", 2)))
    cuts = {"fresh": True, "incumbent": True}
    if "incumbent" in start["lines"] and pin.get("editable") and pin.get("candidate"):
        try:
            from fora.agents import a4_research

            cand = Candidate.from_dict(json.loads(Path(pin["candidate"]).read_text()))
            cuts["incumbent"] = bool(a4_research.applicable(cand))
        except Exception:  # noqa: BLE001 - unreadable: conservative
            cuts["incumbent"] = True
    relax, combine, study = {}, {}, None
    try:  # plan task 12: with [strategy] relaxation on, either line may nominate A4's decomposition variant R
        from fora import strategy as strategies

        values = strategies.settings(settings)
        if values["relaxation"]:
            relax = {"fresh": True, "incumbent": True}
        if values["hybrid"]:  # plan task 13: HR, and each line's five-variant development ablation
            combine = {"fresh": True, "incumbent": True}
            study = {"rounds": 1 + int(values["repeats"]), "variants": 6}  # includes pricing-off control
    except Exception:  # noqa: BLE001 - malformed settings: the run start refuses them; no R reserved here
        relax, combine, study = {}, {}, None
    adversary = dict(a6_adversary.ADVERSARY) | dict(data.get("adversary") or {})
    prepare = observed.get("prepare_s")
    build = observed.get("build_s")
    migration = 0.0 if pin.get("editable") or "incumbent" not in start["lines"] else \
        track_lines.stage_s([*limits, *([tiny] * int(data.get("tiny_cases", 4))), *checks, *sealed], workers=workers)
    plan = track_lines.work_plan(
        cfg, lines=start["lines"], dev=dev, sealed=sealed, checks=checks, workers=workers, seen=measured,
        finalists=selection.Policy.from_settings(settings).finalists, cuts=cuts,
        prepare_s=prepare if prepare is not None else 60.0 * float(cfg.get("prepare_minutes",
                                                                           track_lines.PREPARE_MINUTES)),
        build_s=build if build is not None else 60.0 * float(cfg.get("build_minutes", track_lines.BUILD_MINUTES)),
        probe_s=60.0 * float(adversary.get("minutes", 10)), migration_s=migration, level=level,
        **({"decomposition": relax} if relax else {}), **({"hybrid": combine} if combine else {}),
        **({"ablation": study} if study else {}),
        **({"audit_s": len(config.SIDES) * track_lines.AUDIT_ALLOWANCE_S} if combined.enabled(settings) else {}))
    plan["sources"] = {"prepare": "observed" if prepare is not None else "[paired] prepare_minutes",
                       "build": "observed" if build is not None else "[paired] build_minutes",
                       "cases": {"dev": len(dev), "train": train, "sealed": len(sealed), "checks": len(checks)},
                       "cuts": cuts, **({"decomposition": relax} if relax else {}),
                       **({"hybrid": combine, "ablation": study} if combine else {})}
    return plan


def plan_budget(total: float, *, tracks: list[str], lines: list[str], control: int, historical: list[str],
                estimate, final_s: float, dev_min_s: float, fallback_s: float, cap: int | None = None,
                slots: tuple[int, int] | None = None) -> dict:
    """The plan fixed before dispatch (issue 13): the largest comparison whose reserve leaves both tracks at least
    `dev_min_s` (and a positive window), with `fallback_s` (the guaranteed chain's [fallback] reserve, when there is no
    eligible control) kept apart. The historical batch never exceeds `cap` ([paired] plan_historical; None: no cap):
    the plan reserves only that guaranteed batch, the first ones of the rotation, so the rotation progresses even when
    finalize has no time to spare, and every other deferred version waits for finalize's admission rule
    (ADMISSION_RULE) and the time the tracks did not need. Reduced in this order: the historical batch (in
    `historical`'s rotation order, the first ones kept), then the reserved nominee slots down to one per author
    track; the control is never dropped. `estimate(contenders, historical)` -> final_estimate's dict, calibrated when
    the problem has measured finalize steps (calibrated_estimate). `slots`: (the most, the fewest) nominee slots,
    by default one per track and line, and one per track. Returns {"chosen": step or None, "steps": [...],
    "minimum": the smallest step}."""
    steps: list[dict] = []
    # the floor, one nominee per author track: both tracks keep a place in the comparison
    full, floor = slots or (len(tracks) * len(lines), len(tracks))

    def step(nominees: int, batch: int) -> dict:
        found = estimate(nominees + control + batch, batch)
        comparison = max(final_s, float(found["seconds"]))
        reserve = comparison + fallback_s
        window = total - reserve
        row = {"contenders": nominees + control + batch, "nominees": nominees, "control": control, "historical": batch,
               "comparison_s": round(comparison, 1), "reserve_s": round(reserve, 1), "window_s": round(window, 1),
               "fits": window > 0 and window >= dev_min_s, "estimate": found}
        if "pessimistic_s" in found:  # calibrated (calibrated_estimate): the model it is capped by, for the record
            row["pessimistic_s"] = found["pessimistic_s"]
        steps.append(row)
        return row

    top = len(historical) if cap is None else max(0, min(len(historical), int(cap)))
    sizes = [(full, k) for k in range(top, -1, -1)] + [(n, 0) for n in range(full - 1, floor - 1, -1)]
    for nominees, batch in sizes:
        row = step(nominees, batch)
        if row["fits"]:
            return {"chosen": row, "steps": steps, "minimum": steps[-1]}
    return {"chosen": None, "steps": steps, "minimum": steps[-1]}


def declare_budget(settings, problem, pin: dict, run_dir: Path, *, started: float | None = None) -> dict:
    """The problem's ONE declared budget for both tracks and both starting points (module docstring, step 2), planned
    before dispatch (issue 13, plan_budget): the starting points and the eligible control counted as they will run, the
    development minimum and the fallback reserve protected, the historical batch reduced by the rotation (the rest
    deferred and carried forward in the registry's deferred.json), or an explicit budget HOLD ("hold"): no track
    starts. Writes budget.json (read-only) and returns it."""
    run_dir = Path(run_dir)
    saved, protocol_problems = authenticate(run_dir)
    if (run_dir / DISPATCH).exists() or (saved and (run_dir / BUDGET).exists()):
        raise ValueError(f"{run_dir} was already dispatched: resume its existing budget")
    if saved and not protocol_problems:
        settings = _launch_settings(settings, saved)
        if saved.get("dispatch_version") and _read(run_dir / PIN) != json.loads(json.dumps(pin, default=str)):
            protocol_problems.append("pin.json missing or changed while queued")
    cfg = settings.paired
    started = time.time() if started is None else started
    total = rounds.grant_s(settings, cfg.get("compute_minutes", 200), started)
    team = combined.policy(settings) if combined.enabled(settings) else None  # one portfolio, both tracks' calls
    measured = None
    record = registry.record(settings, registry.key_of(problem, settings), pin["sha256"]) if pin.get("sha256") else None
    seconds = (((record or {}).get("info") or {}).get("scores") or {}).get("public_seconds") or {}
    values = [float(v) for v in seconds.values() if isinstance(v, (int, float))]
    if values:
        measured = max(values)
    names = track_names(settings)
    key, rotation, view = None, {}, {}
    counts: dict = {"why": "no readable registry"}
    try:  # every distinct historical version that may join the common comparison: its time is reserved too
        key = registry.key_of(problem, settings)  # eligible, qualified and awaiting archived ones, each once (issue 03)
        view = registry.view(settings, key)
        historical = [sha for sha, _ in registry.contenders(settings, key, exclude={pin.get("sha256")}, awaiting=True)]
        regressions = int(view.get("regression") or 0)
        # plan task 14: the problem's regression and restored-case counts recomputed at launch (additions included)
        counts = {"key_id": registry.key_id(key)} | registry.regression_tally(registry.home(settings, key))
        rotation = deferred_record(settings, key)
    except Exception:  # noqa: BLE001 - no readable registry: nothing historical to reserve for
        historical, regressions = [], 0
    historical = rotation_order(rotation, historical)
    start = starting_points(settings, pin, view.get("suspended"))
    # plan task 9: one route each (diagnostic-only and ineligible never reserved); a repaired release's slot first
    found_routes = historical_plan(settings, key, historical if key is not None else [], rotation, cfg,
                                   control=pin.get("sha256") if start["control"] else None)
    held, reservable, priority = found_routes["held"], found_routes["reservable"], found_routes["priority"]
    fallback_s = 0.0 if start["control"] else 60.0 * float(selection.section(settings, "fallback").get("reserve_minutes", 10))
    # the development minimum is never below the protected A3/A4 windows of the starting points (fora.track_lines:
    # [paired] search_min_minutes x lines), so a plan that fits always leaves every line its guaranteed search window
    dev_min_s = max(60.0 * float(cfg.get("dev_min_minutes", DEV_MIN_MINUTES)),
                    track_lines.protected_minimum_s(cfg, start["lines"]))
    try:  # the problem's measured finalize steps (CALIBRATION_RULE); read-only
        calibration = calibrate(settings, problem, run_dir, key=key)
    except Exception as error:  # noqa: BLE001 - unreadable records: the pessimistic model, said so
        calibration = {"used": False, "rule": CALIBRATION_RULE, "why": f"calibration failed ({type(error).__name__}: "
                       f"{error}): the pessimistic model"}

    def estimate(contenders: int, batch: int) -> dict:
        return calibrated_estimate(final_estimate(settings, problem, contenders=contenders, measured=measured,
                                                  regressions=regressions, historical=batch), calibration)

    cap = max(0, int(cfg.get("plan_historical", PLAN_HISTORICAL)))
    slots = (team.nominees, 1) if team else (len(names) * len(start["lines"]), len(names))

    def planned(minimum: float) -> dict:
        return plan_budget(total, tracks=names, lines=start["lines"], control=start["control"], historical=reservable,
                           estimate=estimate, final_s=60.0 * float(cfg.get("final_minutes", 20)), dev_min_s=minimum,
                           fallback_s=fallback_s, cap=cap + len(priority), slots=slots)

    # Implementation plan task 1: the tracks' window must hold their actual work (fora.track_lines.WORK_RULE); the work
    # levels are tried in order, each with the comparison reduced first (plan_budget), then "short" (the development
    # minimum alone, every line recording its shortfall), then the hold.
    work, tried, plan, observed = None, [], None, {}
    if cfg.get("plan_work", True):
        try:  # read-only: the problem's earlier runs
            observed = observe_track_work(settings, problem, run_dir, key=key)
        except Exception as error:  # noqa: BLE001 - unreadable records: the allowances
            observed = {"prepare_s": None, "build_s": None, "sources": [],
                        "why": f"observation failed ({type(error).__name__}: {error}): the allowances"}
        found = None
        for level in track_lines.levels_for(start["lines"], ablation=hybrid_on(settings)):
            found = track_work(settings, problem, pin, start, measured=measured, regressions=regressions,
                               observed=observed, level=level)
            need = max(dev_min_s, found["minimum_s"])
            attempt = planned(need)
            tried.append({"level": level, "minimum_s": found["minimum_s"], "dev_min_s": round(need, 1),
                          "fits": attempt["chosen"] is not None,
                          "window_s": (attempt["chosen"] or attempt["minimum"])["window_s"]})
            if attempt["chosen"] is not None:
                work, plan, dev_min_s = found, attempt, need
                break
        if work is None and found is not None:
            best = max((t["window_s"] for t in tried), default=0.0)
            work = found | {"level": "short", "reduced": [*found["reduced"], (
                f"short: the planned work ({found['minimum_s'] / 60:.1f} min even at the {found['level']} level) "
                f"exceeds every window the plan can give ({best / 60:.1f} min at most): the development minimum alone "
                f"({dev_min_s / 60:.1f} min) is protected; the lines take what is left in the rule's order and each "
                "records its shortfall (fora.track_lines)")]}
    if plan is None:
        plan = planned(dev_min_s)
    if work is None:
        work = {"level": "off", "why": "[paired] plan_work = false: the development minimum alone (dev_min_minutes "
                                       "and the protected search windows)", "reduced": [], "variants_cap": None}
    work |= {"rule": track_lines.WORK_RULE, "observed": observed, "levels": tried}
    chosen = plan["chosen"]
    run_key = f"{problem.slug}/{Path(run_dir).name}"
    hold = None
    # Plan task 8: the protocol frozen at launch is authenticated before the budget is declared (a queued run's
    # protocol.json may have been edited while it waited for a slot); a failure holds: no track starts.
    # Check again after planning. The protocol and pin may not change while a queued problem is prepared.
    _, changed = authenticate(run_dir, expected=(saved or {}).get("digest"))
    protocol_problems.extend(reason for reason in changed if reason not in protocol_problems)
    protocol_digest = (saved or {}).get("digest") if saved and not protocol_problems else \
        launch_digests(run_dir).get(LAUNCH)
    if chosen is None:
        minimum = plan["minimum"]
        hold = {"why": f"even the minimum plan ({minimum['contenders']} contender(s): the control and one nominee per "
                       f"author track, no historical version) leaves {minimum['window_s'] / 60:.1f} min for the tracks, "
                       f"below the development minimum of {dev_min_s / 60:.1f} min ([paired] dev_min_minutes) out of "
                       f"{total / 60:.0f} min with {minimum['comparison_s']:.0f} s for the comparison and C5"
                       + (f" and {fallback_s:.0f} s for the guaranteed chain" if fallback_s else ""),
                "minimum_plan": {k: minimum[k] for k in ("contenders", "nominees", "control", "historical",
                                                         "reserve_s", "window_s")},
                "dev_min_s": dev_min_s, "eligible_incumbent": bool(view.get("incumbent")),
                "fallback": "no track starts; the eligible incumbent stays" if view.get("incumbent") else
                            "no track starts; the guaranteed chain designates the best available solver at finalize "
                            "(decision 3)"}
        used = minimum
        batch: list[str] = []
        reserve, window = total, 0.0
    else:
        used = chosen
        batch = reservable[:chosen["historical"]]
        reserve, window = chosen["reserve_s"], chosen["window_s"]
    if protocol_problems:  # plan task 8: never a track under a protocol that cannot be authenticated
        hold = {"why": "the evaluation protocol frozen at launch cannot be authenticated: " + "; ".join(protocol_problems),
                "protocol": list(protocol_problems), "eligible_incumbent": bool(view.get("incumbent")),
                "fallback": "no track starts; the eligible incumbent stays" if view.get("incumbent") else
                            "no track starts; nothing is designated under an unauthenticated protocol (the registry's "
                            "existing designation, if any, stands)"}
        batch = []
    left_out = {sha: ("the budget held: no comparison in this run" if hold else
                      f"{held[sha]['route']}: {held[sha]['why']}; never a reserved slot"
                      + ("; admissible at finalize from spare time after every other waiting version"
                         if held[sha]["route"] == "diagnostic-only" else "; never offered to a comparison")
                      if sha in held else
                      f"repaired release: its predeclared slot did not fit ({REPAIR_RULE[:60]}...); admitted first at "
                      "finalize from spare time"
                      if sha in priority else
                      f"rotation: the plan reserved {len(batch)} of {len(historical)} historical version(s) (at most "
                      f"{cap}, [paired] plan_historical, keeping {dev_min_s / 60:.0f} min of development); admissible "
                      "at finalize from spare time (the admission rule), else taken first next run")
                for sha in historical if sha not in batch}
    share = float(cfg.get("calls_per_track", 1.0))
    calls = tasks.ceilings(settings) if team else {
        role: int(round(share * int(n))) for role, n in (settings.budget.get("calls") or {}).items()}
    contenders = used["nominees"] + used["control"] + len(batch)
    budget = {"declared": _now(), "problem": problem.slug, "experiment": pin["experiment"]["id"],
              "compute_minutes": total / 60.0, "deadline": round(started + total, 3),
              "tracks_deadline": round(started + window, 3), "reserve_s": round(reserve, 1),
              # the tracks' whole window (both run in parallel, each gets all of it): compute_minutes - reserve_s; the
              # per-track split between starting points and between checks and A3/A4 is the coordinator's
              "tracks_window_s": round(window, 1),
              "reserve_rule": "max(final_minutes, estimate of the common comparison of the planned contenders (the "
                              "reserved nominees, the eligible control and the admitted historical versions) with the "
                              "required regressions, its repeats and retries, and C5 with Docker replay), plus the "
                              "[fallback] reserve when there is no eligible control, fixed before any search; the tracks "
                              "keep at least [paired] dev_min_minutes or the budget holds (issue 13). The estimate is "
                              "calibrated from the problem's measured finalize steps when there are any (calibration: "
                              "the safety factor x the measured time, never above the pessimistic model), else the "
                              "pessimistic model",
              "calibration": calibration,
              "contenders": {"nominees": used["nominees"], "control": used["control"], "historical": len(batch),
                             "historical_hashes": batch, "total": contenders},
              "reduction_rule": REDUCTION_RULE,
              "admission_rule": ADMISSION_RULE,
              "work": work,
              "regressions": counts,  # plan task 14: recomputed at launch (fora.registry.regression_counts)
              "plan": {"dev_min_s": dev_min_s, "work_level": work["level"], "fallback_reserve_s": fallback_s,
                       "final_min_s": 60.0 * float(cfg.get("final_minutes", 20)),
                       "control": {"count": start["control"], "why": start["why"]}, "lines": start["lines"],
                       "nominee_lines": slots[0], "historical": batch,
                       "historical_available": len(historical), "historical_cap": cap, "rotation": ROTATION,
                       "routes": {sha: r["route"] for sha, r in found_routes["routes"].items()},
                       "repaired": {"hashes": priority, "slots": len(priority),
                                    "cap": max(0, int(cfg.get("plan_repaired", PLAN_REPAIRED))), "rule": REPAIR_RULE,
                                    "evidence": found_routes["repaired"]},
                       "route_rule": ROUTE_RULE, "recovered": found_routes["recovered"],
                       **({"routes_error": found_routes["error"]} if found_routes.get("error") else {}),
                       "deferred": [{"sha256": sha, "reason": why} for sha, why in left_out.items()],
                       "steps": [{k: v for k, v in row.items() if k != "estimate"} for row in plan["steps"]],
                       "order": "at most plan_historical historical versions (rotation); reduced: historical versions "
                                "first, then nominee slots down to one per author track; never the control"},
              "hold": hold, **({"round": rounds.declared(settings)} if team else {}),
              # plan task 8: the digest the launch recorded, authenticated before the tracks start (a queued run's
              # protocol may have changed while it waited); a protocol that fails holds the budget (protocol_hold)
              "launch_version": LAUNCH_VERSION, "protocol_digest": protocol_digest,
              "protocol": {"authenticated": not protocol_problems and protocol_digest is not None,
                           "integrity": protocol_problems},
              "estimate": used["estimate"], "incumbent_public_seconds": measured,
              "tracks": {n: {"window_s": round(window, 1), "calls": calls, "starting_points": list(start["lines"]),
                             "reserved_lines": [t for t, row in (work.get("lines") or {}).items() if row["reserved"]]
                             if work.get("lines") else list(start["lines"])} for n in names},
              "calls_total": {role: n * len(names) for role, n in calls.items()},
              "short": window < 0.4 * total,
              "per_line": "each track splits its search window, A3/A4 iterations and calls between its starting points; "
                          "a line's unused share passes to the next; A4's share moves to A3 when A4 is not applicable"}
    if (saved or {}).get("dispatch_version"):
        # Exclusive creation also precludes two concurrent resumes from replacing one another's deadline.
        # A crash between the two writes leaves a detectable, incomplete dispatch rather than a fresh grant.
        with (run_dir / DISPATCH).open("x") as f:
            json.dump({"version": 1, PIN: _record_digest(pin), BUDGET: _record_digest(budget)}, f, indent=2)
        _freeze_file(run_dir / DISPATCH)
    _write_once(run_dir / BUDGET, json.dumps(budget, indent=2, default=str).encode())
    if key is not None and historical:  # carried forward: the next run takes the deferred hashes first
        try:
            note_rotation(settings, key, run=run_key, deferred=left_out, current=historical)
        except Exception as error:  # noqa: BLE001 - the plan stands; the record is advisory
            budget["deferred_record_error"] = f"{type(error).__name__}: {error}"
    return budget


def announce(budget: dict, log=print) -> None:
    if budget.get("hold"):
        log(f"budget: HOLD, no track starts: {budget['hold']['why']}; {budget['hold']['fallback']}")
        return
    deferred = len((budget.get("plan") or {}).get("deferred") or [])
    calibration = budget.get("calibration") or {}
    estimate = budget.get("estimate") or {}
    log(f"budget: {budget['compute_minutes']:.0f} min for both tracks and starting points; {budget['reserve_s']:.0f} s "
        f"reserved for the common comparison of {budget['contenders']['total']} contender(s) and C5 before search"
        + (f" (calibrated from {len(calibration.get('sources') or [])} measured finalize step(s) x "
           f"{calibration.get('factor')}; the pessimistic model: {estimate.get('pessimistic_s', 0):.0f} s)"
           if calibration.get("used") else "")
        + (f" ({deferred} historical version(s) deferred by the rotation, admissible at finalize with spare time)"
           if deferred else "")
        + f"; tracks end by {time.strftime('%H:%M:%S', time.localtime(budget['tracks_deadline']))}")


def prepare(settings, problem, run_dir: Path, *, python: str, log=print) -> tuple[dict, dict]:
    """Step 1 and 2 at once: pin.json and budget.json in the run folder (both read-only), for a problem whose
    tracks start right after. fora.run --paired pins at launch but declares each problem's budget only when its
    tracks start (run_all): the clock never runs while a problem waits for a slot."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen = freeze_protocol(settings, problem, run_dir, log=log)
    if frozen.get("integrity"):
        raise ValueError("; ".join(frozen["integrity"]))
    settings = _launch_settings(settings, frozen)
    pin = _read(run_dir / PIN)
    kept = resumed_budget(run_dir)
    if kept is not None:
        if not pin:
            raise ValueError("cannot resume a declared budget without its pin")
        return pin, kept
    if not pin:
        pin = pin_incumbent(settings, problem, run_dir, python=python, log=log)
    budget = declare_budget(settings, problem, pin, run_dir)
    announce(budget, log)
    return pin, budget


def resumed_budget(run_dir: Path) -> dict | None:
    """The budget a resumed paired run already declared (budget.json; None when the run never declared one). Its
    absolute deadlines stand: a resume never re-declares, so the clock never restarts (implementation plan task 1).
    An unreadable or incomplete budget.json is refused (never silently replaced by a fresh window)."""
    run_dir = Path(run_dir)
    path = run_dir / BUDGET
    protocol = _read(run_dir / PROTOCOL)
    if (run_dir / DISPATCH).exists() or (isinstance(protocol, dict) and protocol.get("dispatch_version")) \
            or (not path.is_file() and any(run_dir.glob("*/state.json"))):
        problems = _dispatch_problems(run_dir)
        if problems:
            raise ValueError("; ".join(problems))
    if not path.is_file():
        return None
    data = _read(path, None)
    if not isinstance(data, dict) or not all(isinstance(data.get(k), (int, float)) for k in
                                             ("declared", "deadline", "tracks_deadline")):
        raise ValueError(f"{path} exists but is unreadable or incomplete: the declared budget cannot be resumed and is "
                         "never re-declared (that would restart the clock)")
    return data


def track_sets(name: str, run_dir: Path, budget: dict) -> list[str]:
    """--set items of a paired track's coordinator processes. run.deadline_at is the track's authoritative limit
    (fora.coordinator.phase_clock, CLOCK_RULE): every phase and every resume ends by it."""
    items = [f"run.track={name}", f"run.paired={Path(run_dir).resolve() / PIN}",
             f"run.deadline_at={rounds.clock(run_dir, budget)['tracks_deadline']}", "tracks.cross_reviewer=opposite"]
    if budget.get("protocol_digest"):  # plan task 8: the worker authenticates the protocol against the launch digest
        items.append(f"run.protocol_digest={json.dumps(str(budget['protocol_digest']))}")
    calls = (budget.get("tracks") or {}).get(name, {}).get("calls") or {}
    items += [f"budget.calls.{role}={n}" for role, n in calls.items()]
    return items


# ------------------------------------------------------------------------------------------- finalize


def _independence(binding: dict, pair: dict, author_family: str | None) -> str | None:
    reviewer = list(binding.get("reviewer_models_used") or [])
    authors = list(binding.get("author_models_used") or [])
    if not reviewer:
        return "no reviewer model answered (missing independent review)"
    allowed = list(pair.values())
    outside = sorted({m for m in reviewer + authors if not any(m == a or m.startswith(a + "-") for a in allowed)})
    if outside:
        return f"model(s) {outside} outside the pinned pair answered (a separate experiment)"
    r_fam = {config.family(m) for m in reviewer}
    a_fam = {config.family(m) for m in authors} or ({author_family} if author_family else set())
    if not a_fam:
        return "the review names no author model"
    if r_fam & a_fam:
        return f"self-review: reviewer {reviewer} shares the authors' model family"
    return None


def author_family(settings) -> str | None:
    """The model family that authors a track (None: a combined run's team, whose changes each name their writer)."""
    from fora import tracks

    return next((config.family(m) for m in tracks._configured(settings, "a1")), None)


def portfolio_audit(run_dir: Path, problem) -> dict:
    """The audit a combined run's nominees answer to, in the shape of a track's: PASS unless a verifier defect leaves
    too few sound verifiers for a decision (fora.team_evidence.holds: the one rule)."""
    from fora import team_evidence

    return {"decision": "; ".join(team_evidence.holds(run_dir, problem)) or PASS, "confirmed": 0, "record": None}


def track_protocol(state: dict, digest: str | None) -> str | None:
    """Why a track's work does not count under the protocol frozen at launch (plan task 8; None: it does): a phase
    whose protocol gate held (fora.coordinator._Run.protocol_gate: the protocol could not be authenticated, or the
    worker's settings differed from it), or a phase that ran under another protocol digest."""
    if not digest:
        return None
    reports = (state or {}).get("protocol")
    if not isinstance(reports, dict):
        return "missing worker protocol evidence"
    for phase in ("baseline", "improve"):
        report = reports.get(phase)
        if not isinstance(report, dict) or not report.get("digest") or report.get("held") is not False:
            return f"its track's {phase} phase held or lacks an authenticated protocol record"
        if report["digest"] != digest:
            return (f"its track's {phase} phase ran under protocol {str(report['digest'])[:12]}, not the protocol frozen "
                    f"at launch {str(digest)[:12]}")
    return None


def check_nominee(track_dir: Path, nominee: dict, *, pin: dict, settings, track_rec: dict) -> list[str]:
    """Why a track's nominee cannot enter the common comparison (empty: it can): its bytes, its review (PASS, bound
    to these bytes, independent), the experiment, the audit of its track's A5 tests, its A4 module, and its A4
    decomposition (plan task 12: decomposition_reasons)."""
    reasons = []
    path = Path(track_dir) / str(nominee.get("path") or "")
    try:
        cand = Candidate.from_dict(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError):
        return [f"candidate file {nominee.get('path')} unreadable"]
    sha = releases.sha256(engine.compose(cand.solver, cand.strengthening))
    if sha != nominee.get("sha256") or cand.id != nominee.get("id"):
        reasons.append("its bytes changed since the nomination")
    if "parent" in nominee and nominee.get("parent") != cand.parent:  # plan task 8: never approved as another lineage
        reasons.append(f"its parent changed since the nomination ({nominee.get('parent')!r} -> {cand.parent!r}): an "
                       "approval could not bind the expected parent")
    if (nominee.get("experiment") or track_rec.get("experiment")) != pin["experiment"]["id"]:
        reasons.append(f"nominated under experiment {nominee.get('experiment')}, not {pin['experiment']['id']}")
    record = Path(track_dir) / str(nominee.get("review_record") or "")
    review = _read(record, None)
    binding = _read(record.with_name(record.stem + ".binding.json"), None) if nominee.get("review_record") else None
    if not review or not binding:
        reasons.append("its review record or binding is missing (no independent review)")
    else:
        if binding.get("decision") != PASS or review.get("decision") != PASS:
            reasons.append(f"its review is {binding.get('decision') or review.get('decision')}, not PASS")
        if binding.get("subject") != cand.id:
            reasons.append(f"its review is bound to {binding.get('subject')}, not {cand.id}")
        if binding.get("artifact_sha256") and binding["artifact_sha256"] != sha:
            reasons.append("its review is bound to other bytes")
        why = _independence(binding, pin["experiment"]["pair"], author_family(settings))
        if why:
            reasons.append(why)
    if combined.enabled(settings):  # every change back to an approved root, whoever wrote it (fora.changes)
        reasons += changes.nominee_reasons(Path(track_dir), nominee, sha, pin, settings)
    mode = str(settings.paired.get("audit", AUDIT_DEFAULT)).lower()
    audit = track_rec.get("audit") or {}
    if mode in ("hold", "hold-missing") and audit.get("decision") not in (PASS, "REVISE"):
        reasons.append(f"the audit of its track's A5 tests is missing ({audit.get('decision') or 'not run'})")
    elif mode == "hold" and audit.get("decision") == "REVISE":
        reasons.append(f"the opposite-model audit confirmed {audit.get('confirmed')} defect(s) in its track's A5 tests, "
                       "not corrected: held until A5's tests are corrected"
                       + (f" ({(audit.get('correction') or {}).get('why')})" if audit.get("correction") else ""))
    if cand.strengthening and nominee.get("module"):
        from fora.types import Strengthening

        admitted = False
        for found in sorted((Path(track_dir) / nominee["module"]).glob("module-*.json")):
            try:
                module = Strengthening(**json.loads(found.read_text()))
            except (OSError, ValueError, TypeError):
                continue
            admitted |= module.code.strip() == cand.strengthening.strip() and module.admitted()
        if not admitted:
            reasons.append("its strengthening is not an admitted module of its line")
    proposal = (cand.metrics or {}).get("decomposition") or {}
    is_hybrid = nominee.get("variant") == "HR" or bool((cand.metrics or {}).get("hybrid"))
    if proposal or nominee.get("decomposition") or nominee.get("variant") == "R" or is_hybrid:
        if (binding or {}).get("proposal_sha256") != proposal.get("sha256"):
            reasons.append("its solver review does not bind the admitted decomposition")
        reasons += decomposition_reasons(Path(track_dir), nominee, cand, pin=pin, author_family=author_family(settings))
    if is_hybrid or nominee.get("ablation"):
        from fora import ablation

        frozen = nominee.get("ablation") or {}
        file = f"development/{nominee.get('line')}/ablation.json"
        study = _read(Path(track_dir) / file) if isinstance(frozen, dict) and frozen.get("file") == file else None
        if (not isinstance(study, dict) or study.get("line") != nominee.get("line")
                or ablation.digest(study) != frozen.get("sha256")):
            reasons.append("its frozen development ablation is missing or changed")
        elif is_hybrid:
            measured = (study.get("candidates") or {}).get(ablation.HYBRID)
            if (nominee.get("variant") != "HR" or measured != {"variant": "HR", "candidate": cand.id, "sha256": sha}
                    or (binding or {}).get("ablation_sha256") != frozen.get("sha256")
                    or not ablation.supports_hybrid(study)
                    or study["variants"][ablation.HYBRID]["source_sha256"] != sha):
                reasons.append("its hybrid lacks complete matched pricing evidence bound to these bytes and review")
    return reasons


def decomposition_reasons(track_dir: Path, nominee: dict, cand: Candidate, *, pin: dict,
                          author_family: str | None = None) -> list[str]:
    """Plan task 12: a nominee that integrates an A4 decomposition must carry exactly its line's ADMITTED proposal
    version: the record file names it as final, its claims are all proved (every other claim removed before the variant
    was built), and the version A5 reviewed at C4 has a PASS binding bound to that version's SHA-256 that is an
    independent review of the pinned pair. Empty: it may enter the common comparison."""
    from fora import relaxation

    bound = (cand.metrics or {}).get("decomposition") or {}
    record = _read(Path(track_dir) / str(nominee.get("decomposition") or ""), None) if nominee.get("decomposition") else None
    if not isinstance(bound, dict) or not bound or not isinstance(record, dict):
        return ["its decomposition record is missing (no admitted proposal)"]
    versions = [v for v in record.get("versions") or [] if isinstance(v, dict)]
    final = next((v for v in versions if v.get("sha256") == record.get("final")), None)
    if not record.get("admitted") or final is None or final.get("sha256") != bound.get("sha256"):
        return ["its decomposition is not its line's admitted proposal version"]
    if not isinstance(final.get("proposal"), dict):
        return ["its decomposition proposal is missing"]
    if any(not isinstance(c, dict) or not c.get("id") or c.get("status") != "proved"
           for c in final["proposal"].get("claims") or []):
        return ["its decomposition carries a claim that was not proved"]
    reviewed = next((v for v in versions if v.get("sha256") == final.get("reviewed_sha256")), None)
    review_path = Path(track_dir) / str(final.get("review") or "")
    review = _read(review_path) if final.get("review") else None
    binding = _read(review_path.with_name(review_path.stem + ".binding.json"), None) if final.get("review") else None
    if reviewed is None or not isinstance(binding, dict) or not isinstance(review, dict):
        return ["its decomposition's C4 review record or binding is missing"]
    reasons = []
    for version in (reviewed, final):
        proposal = version.get("proposal")
        if (not isinstance(proposal, dict) or relaxation.proposal_digest(proposal) != version.get("sha256")
                or proposal.get("version") != version.get("version")
                or version.get("proof") != proposal.get("proof")):
            return ["its decomposition proposal changed after review"]
        program = version.get("program")
        if (program is not None and not isinstance(program, str)
                or (releases.sha256(program) if program else None) != version.get("program_sha256")
                or binding.get("program_sha256") != version.get("program_sha256")):
            return ["its decomposition model program changed after review"]
    if binding.get("decision") != PASS or review.get("decision") != PASS:
        reasons.append("its decomposition's C4 review and binding do not both record PASS")
    if (binding.get("checkpoint") != "C4" or review.get("checkpoint") != "C4"
            or reviewed.get("review") != final.get("review")):
        reasons.append("its decomposition review does not match the C4 record")
    claims = final["proposal"].get("claims") or []
    if (bound.get("claims") or []) != [c["id"] for c in claims]:
        reasons.append("its candidate's decomposition claims differ from the admitted proposal")
    if claims:
        evidence = review.get("evidence") or {}
        verdict = evidence.get("verdict") or {}
        if (verdict.get("verdict") != "sound" or verdict.get("covered") is not True or verdict.get("gaps")
                or evidence.get("claims") != "proved" or (evidence.get("checks") or {}).get("status") != "valid"):
            reasons.append("its C4 record does not establish the claimed bounds")
    if reviewed is not final:
        # A post-review version may only mark the reviewed claims proved or strip rejected claims.
        try:
            if claims:
                derived = relaxation.mark_proved(reviewed["proposal"])
            else:
                why_removed = final["proposal"]["removed"][-1]["why"]
                derived = relaxation.remove_claims(reviewed["proposal"], "rejected", why_removed)
        except (IndexError, TypeError, KeyError, ValueError):
            derived = None
        if (derived != final["proposal"] or (final.get("derived_from") or {}).get("sha256") != reviewed["sha256"]):
            reasons.append("its final decomposition does not derive from the reviewed proposal")
    if binding.get("artifact_sha256") != reviewed.get("sha256"):
        reasons.append("its decomposition's C4 review is bound to another proposal version")
    why = _independence(binding, pin["experiment"]["pair"], author_family)
    if why:
        reasons.append(f"its decomposition's C4 review: {why}")
    return reasons


def _dev_seconds(track_dir: Path, cand_id: str) -> float | None:
    """The slowest measured development run of a candidate in its track (seconds), for the time check."""
    found = []
    for path in (Path(track_dir) / "solutions" / cand_id).glob("*.json"):
        if path.name == "candidate.json":
            continue
        data = _read(path, {})
        for row in (data or {}).get("results") or []:
            if isinstance(row, dict) and row.get("status") == "ok" and isinstance(row.get("seconds"), (int, float)):
                found.append(float(row["seconds"]))
    return max(found) if found else None


FALLBACK_DRAW = 200  # draw offset of the fallback ranking's fresh suites (the comparison's fresh draws use 100)


def _draw(problem, kit: Kit, tctx: Context, kind: str, state: dict, *, offset: int = 100) -> tuple[list[Case], dict]:
    """A fresh draw from a track's A5 generator for `kind` (no model call: the generator was written before search);
    `offset` keeps the comparison's draws (100) and the fallback ranking's (FALLBACK_DRAW) apart."""
    from fora.agents import a5_checker as a5

    draw = int(((state.get("suites") or {}).get("draws") or {}).get(kind, 0)) + offset
    try:
        return a5.draw_suite(problem, kit, tctx, kind, draw=draw, write=False)
    except Exception as error:  # noqa: BLE001
        return [], {"error": f"{type(error).__name__}: {error}"}


def kit_runs(run_dir: Path, names) -> tuple:
    """Whose A5 kits judge in the final step when no checker is published: every track's (fora.recompute), or a
    combined run's two verifier folders, never its team."""
    return combined.kit_folders(run_dir) if combined.TEAM in names else tuple(Path(run_dir) / n for n in names)


def answered_models(folder: Path) -> dict[str, dict[str, int]]:
    """Requested model -> {model that answered: calls}, from every calls*.jsonl below a folder."""
    out: dict[str, dict[str, int]] = {}
    for path in sorted(Path(folder).rglob("calls*.jsonl")):
        with path.open(errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict) or "error" in row or not row.get("model"):
                    continue
                answered = str(row.get("answered") or row["model"])
                bucket = out.setdefault(str(row["model"]), {})
                bucket[answered] = bucket.get(answered, 0) + 1
    return out


def _calls_by_role(folder: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for path in sorted(Path(folder).rglob("calls*.jsonl")):
        with path.open(errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and "error" not in row and row.get("role"):
                    role = str(row["role"]).split(":")[0]
                    out[role] = out.get(role, 0) + 1
    return out


def development_rank(entry: dict) -> tuple[float, float]:
    """A nominee's development evidence as the declared reduction reads it: its gain, then its time margin."""
    dev = entry.get("development") or {}
    return (dev.get("gain") if isinstance(dev.get("gain"), (int, float)) else -1.0, dev.get("margin") or 0.0)


def set_apart(settings, key: dict, candidates: dict[str, dict], incumbent: str | None) -> dict[str, dict]:
    """The combined run's nominees that may not become the incumbent (fora.changes.displaces: it
    may not displace the eligible one, or [release] independent_review = "require" rules it out even without one), each
    with the reason "apart": taken off the shortlist before anything is measured. A status that cannot be judged sets
    its candidate apart too."""
    out = {}
    for label, entry in candidates.items():
        try:
            why = changes.displaces(settings, key, entry.get("review_status") or entry["sha256"], incumbent)
        except Exception as error:  # noqa: BLE001 - never approved by a failed check
            why = f"its review status could not be judged ({type(error).__name__}: {error})"
        if why:
            out[label] = entry | {"apart": str(why)}
    return out


def recorded_bar(settings, key: dict, sha: str, incumbent: str | None) -> str | None:
    """set_apart's rule for a recorded solver of a combined run: why its release would hold even if it won (None: it may
    win). One author family can still be approved independently by the other model; code of both only through its
    recorded changes."""
    from fora import coordinator

    authors = coordinator.recorded_authors(settings, key, sha)["models"]
    if not authors:
        return coordinator.UNKNOWN_AUTHORS
    status = registry.INDEPENDENT if len({config.family(m) for m in authors}) == 1 else \
        changes.attainable(settings, changes.recorded(settings, key, sha))
    if status is None:
        return "both models wrote it and its recorded changes do not show how: no final approval can cover it"
    return changes.displaces(settings, key, status, incumbent)


def noncompeting(name: str, cases: list[Case], measure, *, cutoff: float, **profile) -> tuple[dict, bool]:
    """selection.reference_profile through finalize's `measure`, stopped at `cutoff`: (the measurement, whether the
    cutoff interrupted it: then it is no evidence)."""
    interrupted = False

    def diagnostic(name, batch, label, seed):
        nonlocal interrupted
        # selection.measure treats runner errors as missing observations and may attempt retries.
        if interrupted or time.time() >= cutoff:
            interrupted = True
            raise BudgetExceeded("reference cutoff reached")
        try:
            return measure(name, batch, label, seed, cutoff=cutoff)
        except BudgetExceeded:
            interrupted = True
            raise

    found = selection.reference_profile(name, cases, diagnostic, **profile)
    return found, interrupted


def held_fallback(problem, settings, run_dir: Path, kits: dict, by_name: dict, states: dict, why: str, *,
                  python: str, deadline: float, digest: str | None, log=print) -> dict | None:
    """A combined run whose comparison never opened (the team did not close its shortlist: a round cut short after the
    baseline wave, a killed phase; or missing evidence holds the decision): nothing is compared or released, but the
    problem still gets a solver. None: the eligible incumbent stays. Else the guaranteed chain ranks the team's own
    solvers (its baseline first of all) with the registry's records, and constructs one while none passes. The team's
    folder counts only when its baseline phase ran under the protocol frozen at launch."""
    from fora import coordinator, team_evidence

    if registry.view(settings, registry.key_of(problem, settings))["incumbent"]:
        return None
    folder = run_dir / FINAL
    ctx = Context(run_dir=folder, settings=settings, python=python, log=log,
                  workers=max(1, int(settings.run.get("workers", 2))), kit_runs=combined.kit_folders(run_dir),
                  budget=Budget(dict(settings.budget.get("calls") or {}), None))
    state = coordinator.load_state(folder) or coordinator.new_state(problem.slug, FINAL)
    run = coordinator._Run(problem, ctx, state=state)
    listed = kits | {combined.TEAM: team_evidence.required_kit(run_dir)}
    run.regression_kits = [(n, kit) for n, kit in listed.items() if kit is not None]
    team = states[combined.TEAM]
    baseline = (team.get("protocol") or {}).get("baseline") if isinstance(team.get("protocol"), dict) else None
    trusted = isinstance(baseline, dict) and baseline.get("held") is False and baseline.get("digest") == digest
    ledger: dict = {}
    pool = run.external_pool([run_dir / combined.TEAM] if trusted else [], ledger=ledger)
    if trusted:
        run.reviewed = team_formulation(run_dir)
    run.full = ctx.budget.deadline = run.within_round(max(deadline, time.time() + run.rescue_reserve))
    chosen = run.chain(pool, why[:600], ledger=ledger, construct=True, validation=lambda: fallback_suites(
        problem, run, kits, list(kits), run_dir, by_name, states, python=python, deadline=run.full,
        workers=ctx.workers, log=log))
    run.save()
    return {k: chosen.get(k) for k in ("tier", "sha256", "name", "source", "candidate", "unresolved", "ranking", "why",
                                       "pool_ledger", "designated", "not_designated")} | {"team_pool": trusted}


def team_formulation(run_dir: Path) -> Formulation | None:
    """The team's formulation, which a construction of the final step starts from (None: A1 writes one)."""
    from fora import coordinator

    data = _read(Path(run_dir) / combined.TEAM / coordinator.FORMULATION)
    return Formulation.from_dict(data) if isinstance(data, dict) else None


def settled(settings, problem, run_dir: Path) -> bool:
    """Whether a resumed launch leaves the run's final step alone: it finished, its comparison was measured and decided,
    and the problem has an eligible solver or a designated one that passes every public case. Not settled: a killed
    step, a comparison held for missing evidence, no solver or a last resort only, and a release that no reviewer
    judged (unjudged). A veto is a verdict: it stays."""
    record = _read(Path(run_dir) / FINAL / RECORD, {}) or {}
    if "seconds" not in record or not any(row.get("Q") is not None for row in record.get("head_to_head") or []) \
            or (record.get("outcome") or {}).get("outcome") == selection.HOLD or unjudged(run_dir, record):
        return False
    try:
        key = registry.key_of(problem, settings)
        return bool(registry.view(settings, key)["incumbent"]) \
            or (registry.fallback(settings, key) or {}).get("tier") == fallbacks.FALLBACK  # whichever run designated it
    except Exception:  # noqa: BLE001 - nobody can say that a solver is in place
        return False


def unjudged(run_dir: Path, record: dict) -> bool:
    """Whether the winner's release was held without a verdict on it: C5 could not be completed (a hold before the
    approval was asked), or the approval could not be obtained (no answer, or another model answered) while no reviewer
    rejected it."""
    release = record.get("release") or {}
    approval = release.get("approval") or {}
    if release.get("outcome") != "hold" or not approval.get("requested"):
        return release.get("outcome") == "hold"
    if not approval.get("record"):
        return True  # the time ran out before anybody was asked
    decision, folder = record.get("decision") or {}, Path(run_dir) / FINAL
    if decision.get("historical"):
        folder = folder / "historical" / decision["sha256"][:12]
    evidence = (_read(folder / approval["record"], {}) or {}).get("evidence") or {}
    halves = [h for h in evidence.get("critiques") or [] if h.get("why")] or [evidence.get("approval") or {}]
    return all(h.get("answered") is False for h in halves)


def held_budget(problem, run_dir: Path, pin: dict, budget: dict, *, overrides: dict, python: str, log=print,
                root: Path | None = None) -> dict:
    """Finalize of a run whose budget HELD at dispatch (issue 13, budget.json "hold"): no track started and nothing is
    opened or compared; the paired record and final/state.json ("budget_hold") say why. The eligible incumbent stays;
    with none, decision 3 applies: the guaranteed chain runs at the problem level in final/ (coordinator.rescue_phase
    on the shared registry: a rechecked rollback, else the best available solver, else A2's feasible construction)."""
    from fora import coordinator, tracks

    folder = Path(run_dir) / FINAL
    folder.mkdir(parents=True, exist_ok=True)
    # Plan task 8: the rescue is authenticated before use like finalize: it runs under the protocol frozen at launch
    # (its whole configuration), and not at all when that protocol cannot be authenticated or reproduced.
    saved, integrity = load_protocol(run_dir, budget)
    overrides, protocol = apply_protocol(saved, overrides, problem, root, integrity=integrity)
    base = tracks._load(overrides, None, root)
    hold = dict(budget["hold"])
    why = f"budget hold: {hold.get('why')}"
    try:
        incumbent = registry.view(base, registry.key_of(problem, base))["incumbent"]
    except Exception:  # noqa: BLE001 - unreadable registry: the chain decides
        incumbent = None
    kept = pin.get("version") if incumbent and incumbent == pin.get("sha256") else incumbent
    record: dict = {"problem": problem.slug, "run": Path(run_dir).name, "time": _now(), "experiment": pin.get("experiment"),
                    "pin": {k: pin.get(k) for k in ("sha256", "version", "editable", "loader", "qualified", "token",
                                                    "why", "suspended")},
                    "budget_hold": hold, "tracks": {}, "shortlist": [], "held": [], "duplicates": [], "control": None,
                    "historical": [], "archived": [], "reductions": [], "contenders": [], "protocol": protocol,
                    "outcome": {"outcome": selection.HOLD, "winner": None, "ranking": [], "why": why, "suspend": None},
                    "decision": {"released": None, "outcome": selection.HOLD, "kept": kept, "why": why}}
    state = coordinator.load_state(folder) or coordinator.new_state(problem.slug, FINAL)
    state.update(status="held", budget_hold=hold | {"time": _now()})
    state.setdefault("history", []).append({"time": _now(), "phase": FINAL, "stage": "budget", "event": "hold",
                                            "why": why[:600]})
    coordinator.save_state(folder, state)
    (folder / RECORD).write_text(json.dumps(record, indent=2, default=str))
    log(f"paired: {why}")
    if incumbent is None and protocol.get("held"):  # plan task 8: nothing is designated under an unauthenticated
        record["fallback"] = {"held": True, "why": (  # or unreproducible protocol; an existing designation stands
            "the guaranteed chain did not run: the evaluation protocol frozen at launch cannot be authenticated or "
            "reproduced (" + "; ".join([*(protocol.get("integrity") or []), *(d["path"] for d in
                                        protocol.get("unrestorable") or [])][:8]) + ")")}
        (folder / RECORD).write_text(json.dumps(record, indent=2, default=str))
        log(f"paired: {record['fallback']['why']}")
    elif incumbent is None:  # decision 3: never without a solver
        ctx = Context(run_dir=folder, settings=base, python=python, log=log, workers=int(base.run.get("workers", 2)),
                      budget=Budget(dict(base.budget.get("calls") or {}), None))
        try:
            state = coordinator.rescue_phase(problem, ctx) or {}
            chosen = state.get("fallback") or {}
            record["fallback"] = {"status": state.get("status"), **{k: chosen.get(k) for k in ("tier", "sha256", "why")}}
        except Exception as error:  # noqa: BLE001 - recorded; the package builder still ranks the recorded evidence
            record["fallback"] = {"error": f"{type(error).__name__}: {error}"}
        (folder / RECORD).write_text(json.dumps(record, indent=2, default=str))
    return record


# ------------------------------------------------------------------------------------------- the experiment's own changes


def experiment_actors(run_dir: Path, names: list[str], settings: dict, states: dict, pin: dict,
                      suspended: dict) -> dict:
    """Issue 08 inside ONE paired experiment: the registry actors of this run's tracks whose changes finalize counts as
    the experiment's own (coordinator.own_update_token `experiment`). A track that finds the pinned bytes failing a
    known-feasible blocking regression case suspends them in the shared registry (_Run.check_incumbent_line, or the
    repair of an incumbent copy with the same bytes) and the witnesses join the key's regression suite. The common
    comparison runs only after both tracks closed, so it already reads that state: the suspended control is dropped
    and the witness is among the required regressions. Such a change is no reason for a new comparison (StockSim,
    22 December: the Opus track's genuine suspension of 14e906614129 held the winner O/fresh before C5).

    A track's change is VERIFIED when its actor is exactly this run's "coordinator <slug>/<run id>/<track>"
    (coordinator.actor_of its folder), the pinned hash is suspended in the registry (`suspended`: the key's view) and
    the track's own state.json records that suspension in the shared registry ("suspended", scope not track-local).
    Only those actors are returned; own_update_token then accepts from them nothing but the suspension of the pinned
    hash and its witnesses. Returns {"actors": [...], "tracks": {track: {"actor", "verified", "why"}}}."""
    from fora import coordinator

    sha = pin.get("sha256")
    out: dict = {"actors": [], "tracks": {}}
    for n in names:
        actor = coordinator.actor_of(settings[n], Path(run_dir) / n)
        noted = [e for e in (states.get(n) or {}).get("suspended") or []
                 if e.get("sha256") == sha and e.get("scope") != "track"]
        if not sha:
            why = "no pinned incumbent"
        elif sha not in (suspended or {}):
            why = "the pinned incumbent is not suspended in the registry"
        elif not noted:
            why = "the track's state.json records no suspension of the pinned incumbent in the shared registry"
        else:
            why = f"the track's state.json records the suspension: {str(noted[-1].get('why'))[:200]}"
            out["actors"].append(actor)
        out["tracks"][n] = {"actor": actor, "verified": actor in out["actors"], "why": why}
    return out


def experiment_coverage(problem, settings, kits: list, required: tuple, rows: list[str], *, reserved: set[str],
                        gated: set[str]) -> tuple[tuple, dict]:
    """The regression rows the experiment's tracks added or noted with their suspension of the pinned incumbent
    (own_update_token "experiment_regressions") against the evidence. `gated`: the case names the comparison ran; a
    row it ran under its required-list id counts "in_comparison". The list C5 runs is refreshed from the registry with
    the comparison's ids kept (coordinator.required_regressions(base=required)), so a row the gates never ran
    ("c5_only") is still faced by the winner natively and in Docker before release. Returns (the required list for C5,
    {"rows", "in_comparison", "c5_only", "missing", "problems"}); a row in "missing" (in neither list) holds the
    release."""
    from fora import coordinator
    from fora import required as required_list

    def ids(listed: tuple) -> dict[str, str]:  # registry row name -> the list's case id
        out = {}
        for entry in (listed[1] or {}).get("cases") or []:
            for source in entry.get("sources") or []:
                if str(source).startswith(f"{required_list.REGISTRY}:"):
                    out[str(source).split(":", 1)[1]] = entry["id"]
        return out

    before = ids(required)
    fresh = coordinator.required_regressions(problem, settings, kits, reserved=reserved, base=required)
    now = ids(fresh)
    ran = [r for r in rows if before.get(r) in gated]
    return fresh, {"rows": list(rows), "in_comparison": ran, "c5_only": [r for r in rows if r not in ran and r in now],
                   "missing": [r for r in rows if r not in now], "problems": list(fresh[1].get("problems") or [])}


def reference_cost(settings, problem, *, measured: float | None, scored: int, repeat_cases: int, regressions: int,
                   policy, workers: int, calibration: dict | None = None) -> dict:
    """The non-competing reference (finalize 5b, REFERENCE_RULE): ONE cost model, used by the time check (final_need)
    to admit it and by 5b before it runs. Its run on the scored cases with the repeats and retries (the pessimistic
    model: final_need's per-case cost for one solver), calibrated like the comparison when the budget declared a
    calibration (the factor x the measured seconds per case run x its case runs, never above the model), and what the
    winner's C5 still needs after it (calibrated likewise: the measured C5 x the factor, else the model's C5 and review
    allowance). The reference runs only when both fit before the deadline beside the [fallback] reserve, so it never
    takes C5's time. Returns {"reference_s", "c5_s", "model_reference_s", "calibrated"}."""
    limit = max(_limits(problem))
    data = settings.data or {}
    parts = comparison_seconds([per_case_seconds(limit, measured, factor=1.5)], cases=scored, repeat_cases=repeat_cases,
                               policy=policy, workers=workers)
    final = int((data.get("suites") or {}).get("final_min", 2)) + int((data.get("suites") or {}).get("final_typical", 1))
    c5 = c5_seconds(settings, limit=limit, public=len(problem.public), final=final, regressions=regressions,
                    workers=workers)
    model_ref = sum(parts.values()) if scored > 0 else 0.0
    model_c5 = c5["native_s"] + c5["docker_s"] + review_seconds(settings)
    out = {"reference_s": round(model_ref, 1), "c5_s": round(model_c5, 1), "model_reference_s": round(model_ref, 1),
           "calibrated": False}
    if (calibration or {}).get("used"):
        found = calibrated_seconds(calibration, contenders=0, case_runs=0, c5_model_s=model_c5, setup=False,
                                   extra_runs=(scored + policy.repeats * repeat_cases) if scored > 0 else 0)
        out.update(reference_s=round(min(model_ref, found["comparison_s"]), 1), c5_s=round(found["c5_s"], 1),
                   calibrated=True)
    return out


reference_seconds = reference_cost  # 5b's name for the same model (one cost model: REFERENCE_RULE)


def fallback_suites(problem, run, kits: dict, names: list[str], run_dir: Path, settings: dict, states: dict, *,
                    python: str, deadline: float, workers: int, log=print) -> list[Case]:
    """The scored cases of the final fallback ranking (decision 3; coordinator._Run.chain `validation`). The
    comparison's suites retired with its decision and the final step has no A5 generator of its own, so each track's
    A5 generator draws one fresh ordinary and one fresh adversarial suite (no model call: the generators were written
    before search), frozen in the store like every suite (inputs never seen before in any role, verified witnesses
    only). Every member of the pool then runs these same validation cases beside the same public and regression
    cases. Called by the ranking only when its time check holds them; a track without a kit or a draw the store
    rejects adds nothing (fewer scored cases, for every member alike)."""
    out: list[Case] = []
    taken: set[str] = set()
    for n in names:
        if kits.get(n) is None:
            continue
        tctx = Context(run_dir=Path(run_dir) / n, settings=settings[n], python=python, log=log, workers=workers,
                       budget=Budget({"a5": 0}, deadline), kit_runs=kit_runs(run_dir, names))
        for kind in suites.SCORED_KINDS:
            drawn, info = _draw(problem, kits[n], tctx, kind, states.get(n) or {}, offset=FALLBACK_DRAW)
            members = run.freeze_suite(kind, drawn, info, purpose="the paired run's fallback ranking (decision 3)") \
                if drawn else []
            kept = [c for c in members if c.name not in taken]
            taken |= {c.name for c in kept}
            out += kept
    return out


def quality_note(name: str, against: dict, sha: str) -> str:
    """The quality-regression note of a solver adopted in place of a suspended incumbent that scores better on ordinary
    validation (selection.against_reference): carried into the registry's publication or fallback "why" (its marker
    selection.QUALITY_REGRESSION is what fora.submission build looks for) and paired.json."""
    gain, required = against["gain"], against["required"]
    return (f"QUALITY REGRESSION ({selection.QUALITY_REGRESSION}): {name} is worse on ordinary validation than the "
            f"suspended incumbent {sha[:12]}: V {against['V']:.6f} vs {against['reference_V']:.6f} (gain "
            f"{gain['V']:+.6f}, beyond the required {required['V']:.6f}); Q {against['Q']:.6f} vs "
            f"{against['reference_Q']:.6f} (gain {gain['Q']:+.6f}); adopted anyway, because the suspended incumbent "
            "fails a blocking case")


def finalize(problem, run_dir: Path, *, python: str, sets: list[str] | None = None, log=print,
             root: Path | None = None) -> dict:
    """The common comparison of a paired run (module docstring, step 4). Returns the record (also paired.json)."""
    from fora import coordinator, tracks
    from fora.agents import a5_checker as a5

    run_dir = Path(run_dir)
    # The launch metadata first (issues 13 and 14): what the run declared at launch decides what finalize may open.
    pin = _read(run_dir / PIN, None)
    budget = _read(run_dir / BUDGET, None)
    if not pin or not budget:
        raise SystemExit(f"{run_dir}: no {PIN} / {BUDGET}: not a paired run (fora.paired prepare makes them)")
    overrides = coordinator.parse_sets(sets)
    overrides.setdefault("tracks", {})["cross_reviewer"] = "opposite"
    if budget.get("hold"):  # issue 13: the budget held at dispatch: no track started, nothing is opened or compared
        return held_budget(problem, run_dir, pin, budget, overrides=overrides, python=python, log=log, root=root)
    # Issue 14: the protocol saved at launch, authenticated against the launch record, never the settings as they are
    # now (or a hold with the difference report); the specification, checker and environment are those of launch.
    saved, integrity = load_protocol(run_dir, budget)
    overrides, protocol = apply_protocol(saved, overrides, problem, root, integrity=integrity)
    base = tracks._load(overrides, None, root)
    names = track_names(base)
    launch_key, key_now = pin.get("key_id"), registry.key_id(registry.key_of(problem, base))
    if launch_key and launch_key != key_now:  # the pin's registry key: the same key throughout, legacy runs included
        protocol["held"] = True
        protocol["integrity"] = [*(protocol.get("integrity") or []), f"the registry key changed since launch "
                                 f"({launch_key} -> {key_now}): the specification, checker or environment differs"]
    folder = run_dir / FINAL
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / RECORD).is_file():  # a repeated finalize keeps the earlier record
        n = 1
        while (folder / f"{RECORD[:-5]}-{n}.json").exists():
            n += 1
        (folder / RECORD).rename(folder / f"{RECORD[:-5]}-{n}.json")
    started = time.time()
    rounds.resume(run_dir, budget)  # a combined run's problem that still waited for its improve phase works again
    deadline = rounds.clock(run_dir, budget)["deadline"]
    paired_overrides = {**overrides, "run": {**overrides.get("run", {}), "paired": str((run_dir / PIN).resolve())}}
    sources = kit_sources(run_dir, base)  # the folders with A5's kits and sealed suites: the tracks, in a paired run
    settings = {n: tracks._load(paired_overrides, n, root) for n in dict.fromkeys([*names, *sources])}
    record: dict = {"problem": problem.slug, "run": run_dir.name, "time": round(started, 3),
                    "experiment": pin["experiment"], "cross_reviewer": "opposite", "historical": [],
                    "pin": {k: pin.get(k) for k in ("sha256", "version", "editable", "loader", "qualified", "token",
                                                    "why", "suspended")},
                    "tracks": {}, "shortlist": [], "held": [], "duplicates": [], "control": None, "reductions": [],
                    "evidence": {}, "decision": None, "protocol": protocol, "archived": []}

    def save() -> None:
        (folder / RECORD).write_text(json.dumps(record, indent=2, default=str))
        if "seconds" in record and not protocol.get("held") and combined.enabled(base):
            experience.remember(base, problem, registry.key_of(problem, base), run_dir, record, log)
        if "seconds" in record:
            from fora import history
            history.capture(base, problem.slug, run_dir, log)

    if protocol.get("held"):  # the protocol is lost or rewritten, or the code or the problem's key changed since launch:
        #                       nothing is opened, nothing is decided (issue 14)
        report = "; ".join([*(protocol.get("integrity") or []),
                            *(f"{d['path']}: {str(d['launch'])[:80]} -> {str(d['now'])[:80]}"
                              for d in (protocol.get("unrestorable") or [])[:12])])
        why = f"hold: the evaluation protocol frozen at launch cannot be reproduced ({report})"
        record["outcome"] = {"outcome": selection.HOLD, "winner": None, "ranking": [], "why": why, "suspend": None}
        record["decision"] = {"released": None, "outcome": selection.HOLD, "kept": None, "why": why}
        record["seconds"] = round(time.time() - started, 1)
        save()
        log(f"paired: {why}")
        return record

    # 1. Both tracks closed: their nominees, audits, lines and the models that answered.
    states, kits, incomplete = {}, {}, []
    for n in names:
        track_dir = run_dir / n
        state = _read(track_dir / coordinator.STATE)
        if not isinstance(state, dict) or not isinstance(state.get("paired"), dict):
            state = {}  # missing or malformed evidence cannot establish a closed shortlist
        states[n] = state
        rec = state.get("paired") or {}
        phases = state.get("protocol")
        worker = track_protocol(state, (saved or {}).get("digest"))
        if worker:
            incomplete.append(f"{n}: {worker}")
        if not rec.get("closed") or state.get("status") != "closed":
            incomplete.append(f"{n}: the track did not close its shortlist")
        record["tracks"][n] = {
            "status": state.get("status") or "missing", "closed": rec.get("closed"), "experiment": rec.get("experiment"),
            "authors": tracks._configured(settings[n], "a1"), "a5": tracks._configured(settings[n], "a5"),
            "audit": rec.get("audit"),
            "lines": {tag: {"why": (line or {}).get("why"), "nominee": ((line or {}).get("nominee") or {}).get("id"),
                            "variants": [{k: v.get(k) for k in ("variant", "candidate", "score", "skipped", "decision")}
                                         for v in (line or {}).get("variants") or []],
                            "budget": (line or {}).get("budget")}
                      for tag, line in (rec.get("lines") or {}).items()},
            "nominees": [{k: x.get(k) for k in ("id", "line", "variant", "sha256", "review_record", "why")}
                         for x in rec.get("nominees") or []],
            "answered": answered_models(track_dir), "unresolved": state.get("unresolved") or [],
            "protocol": {phase: {k: (r or {}).get(k) for k in ("digest", "held", "why")}
                         for phase, r in (phases.items() if isinstance(phases, dict) else []) if isinstance(r, dict)}}
    if combined.enabled(base):
        from fora import team_evidence

        defects = {combined.VERIFIERS[side]: why for side, why in team_evidence.defects(run_dir).items()}
        # missing evidence holds the whole decision, a historical solver's included: nothing is opened
        incomplete += team_evidence.shortlist_holds(run_dir, problem, states[combined.TEAM].get("paired") or {})
    else:
        defects = {}
    for n, source in sources.items():
        kit_file = source / coordinator.KIT
        if n in names:
            kits[n] = Kit.from_dict(json.loads(kit_file.read_text())) if kit_file.is_file() else None
        else:  # the same A5 record that was self-tested and is used by recompute.Judge
            kits[n] = a5.load_kit(source)
            states[n] = found if isinstance(found := _read(source / coordinator.STATE), dict) else {}
            record.setdefault("verifiers", {})[n] = {
                "a5": settings[n].models("a5"), "kit": kits[n] is not None, "answered": answered_models(source),
                "audit": (states[n].get("paired") or {}).get("audit"), "defect": defects[n]}
            if defects[n]:  # its tests are no gate; the witnesses of its frozen suites were judged by the run's judge
                kits[n] = None
    if incomplete:
        why = "hold before opening common validation: " + "; ".join(incomplete)
        record["outcome"] = {"outcome": selection.HOLD, "winner": None, "ranking": [], "why": why, "suspend": None}
        record["decision"] = {"released": None, "outcome": selection.HOLD, "kept": None, "why": why}
        if combined.enabled(base):
            record["fallback"] = held_fallback(problem, base, run_dir, kits, settings, states, why, python=python,
                                               deadline=deadline, digest=(saved or {}).get("digest"), log=log)
        record["seconds"] = round(time.time() - started, 1)
        save()
        log(f"paired: {why}")
        return record
    save()

    # 2. Shortlist: checks, exact-hash deduplication, the unchanged incumbent once as the control.
    candidates: dict[str, dict] = {}
    seen: dict[str, str] = {}
    pinned_ok = bool(pin.get("sha256")) and Path(str(pin.get("path") or "")).is_file() and \
        releases.sha256(Path(pin["path"]).read_bytes()) == pin["sha256"]
    key = registry.key_of(problem, base)
    view = registry.view(base, key)
    for n in names:
        rec = states[n].get("paired") or {}
        if n not in sources:  # a combined run's team: its nominees answer to both verifiers' tests
            rec = rec | {"audit": portfolio_audit(run_dir, problem)}
        for nominee in rec.get("nominees") or []:
            label = f"{short(n)}/{nominee.get('line')}"
            if label in candidates:  # one line of a combined portfolio may nominate several variants
                label = f"{label}-{nominee.get('variant')}-{str(nominee.get('sha256'))[:6]}"
            reasons = check_nominee(run_dir / n, nominee, pin=pin, settings=settings[n], track_rec=rec)
            audit = rec.get("audit") or {}
            entry = {"name": label, "track": n, "line": nominee.get("line"), "variant": nominee.get("variant"),
                     "candidate": nominee.get("id"), "sha256": nominee.get("sha256"), "origin": nominee.get("origin"),
                     **({"parent": nominee.get("parent")} if "parent" in nominee else {}),
                     **({"review_status": nominee["review_status"]} if "review_status" in nominee else {}),
                     "review_record": nominee.get("review_record"), "development": nominee.get("development"),
                     "tests_audit": {"decision": audit.get("decision"), "confirmed": audit.get("confirmed"),
                                     "record": audit.get("record")}}
            if reasons:
                record["held"].append(entry | {"why": reasons})
                continue
            sha = nominee["sha256"]
            if pinned_ok and sha == pin["sha256"]:
                record["duplicates"].append(entry | {"same_as": CONTROL})
                continue
            if sha in seen:
                record["duplicates"].append(entry | {"same_as": seen[sha]})
                continue
            seen[sha] = label
            candidates[label] = entry
    control = None
    if pinned_ok:
        if pin["sha256"] in view["suspended"]:
            record["control_why"] = f"the pinned incumbent was suspended: {view['suspended'][pin['sha256']].get('why')}"
        elif not replayable(pin):
            record["control_why"] = "a legacy release without editable source that did not qualify as a replay control"
        else:
            control = {"name": CONTROL, "sha256": pin["sha256"], "version": pin.get("version"),
                       "text": Path(pin["path"]).read_text()}
            record["control"] = {k: v for k, v in control.items() if k != "text"}
    elif pin.get("sha256"):
        record["control_why"] = "the pinned copy is missing or changed"
    apart: dict[str, dict] = {}
    if combined.enabled(base):
        apart = set_apart(base, key, candidates, pin["sha256"] if control else None)
        for label in apart:  # never a contender: measured after the comparison, with the time left (5c)
            candidates.pop(label)
        extra = sorted(candidates, key=lambda label: development_rank(candidates[label]), reverse=True)[
            combined.policy(base).nominees:]
        beyond = "beyond the portfolio's nominee limit ([combined] nominees), by development evidence"
        record["held"] += [candidates.pop(label) | {"why": [beyond]} for label in extra]
        record["apart"] = list(apart.values())
    record["shortlist"] = list(candidates.values())
    # Amendment section 1 and issue 03: every ELIGIBLE historical version of the problem and every QUALIFIED archived
    # candidate (registry.contenders: never the incumbent, a suspended hash or one with a recorded failure; each once)
    # joins the same comparison on the same fresh frozen suites, deduplicated by exact hash. One may win and be
    # re-published through the registry.
    historical: dict[str, dict] = {}
    taken = {e["sha256"] for e in candidates.values()} | ({pin["sha256"]} if control else set())
    # Issue 13: the historical batch the budget plan admitted before dispatch runs (budget.json "plan"); every other
    # historical hash is deferred and waits (`waiting`, in the registry's listing order) for the admission rule of the
    # time check (3b, budget.json admission_rule): admitted from spare time, else never run here and carried forward
    # in the registry's deferred.json.
    planned = set((budget.get("plan") or {}).get("historical") or []) if budget.get("plan") else None
    unplanned: dict[str, str] = {}
    waiting: dict[str, dict] = {}  # name -> {"sha256", "info"} (eligible or qualified) or {"sha256", "archived": entry}

    def eligible_entry(sha: str, info: dict | None) -> dict:
        """The comparison entry of an eligible (or qualified) historical version: its exact bytes from the registry
        (raises when they cannot be read) and its recorded metadata. One path for planned and admitted versions."""
        text = registry.solver_bytes(base, key, sha).decode()
        meta = (registry.record(base, key, sha) or {}).get("info") or {}
        timed = [float(v) for v in ((meta.get("scores") or {}).get("public_seconds") or {}).values()
                 if isinstance(v, (int, float)) and not isinstance(v, bool)]
        return {"name": f"hist/{sha[:12]}", "sha256": sha, "text": text, "version": meta.get("ledger_version")
                or meta.get("version"), "candidate": meta.get("candidate"), "origin": meta.get("origin"),
                "run": meta.get("run"), "eligible_since": (info or {}).get("since"), "why": (info or {}).get("why"),
                "public_seconds": max(timed) if timed else None}

    same = {e["sha256"]: label for label, e in candidates.items()} | ({pin["sha256"]: CONTROL} if control else {})
    for sha, info in registry.contenders(base, key):
        if sha in view["suspended"]:
            continue
        if sha in taken:
            record["historical"].append({"sha256": sha, "duplicate": True, "same_as": same.get(sha)})
            continue
        if combined.enabled(base) and (bar := recorded_bar(base, key, sha, pin["sha256"] if control else None)):
            record["historical"].append({"sha256": sha, "name": f"hist/{sha[:12]}", "skipped": bar})
            continue
        if planned is not None and sha not in planned:
            unplanned[sha] = DEFER_UNPLANNED
            record["historical"].append({"sha256": sha, "name": f"hist/{sha[:12]}", "deferred": DEFER_UNPLANNED})
            waiting[f"hist/{sha[:12]}"] = {"sha256": sha, "info": info}
            continue
        try:
            entry = eligible_entry(sha, info)
        except (OSError, UnicodeDecodeError, registry.Refused) as error:
            record["historical"].append({"sha256": sha, "skipped": f"{type(error).__name__}: {error}"})
            continue
        taken.add(sha)
        historical[entry["name"]] = entry
        record["historical"].append({k: v for k, v in entry.items() if k != "text"})
    # Issue 03: archived candidates AWAITING qualification join the same comparison once each, under the same gates,
    # limits and attempt rules; this comparison qualifies (or suspends) them. Importing never made one eligible.
    archived: set[str] = set()
    blocked_authors: dict[str, list[str]] = {}

    def join_archived(entry: dict) -> dict:
        """An archived candidate awaiting qualification joins the comparison (planned, or admitted at the time check):
        measured under the same gates, settled afterwards (_Run.settle_archived), blocked when its authorship is
        unknown. Returns its paired.json "historical" row."""
        taken.add(entry["sha256"])
        historical[entry["name"]] = entry | {"public_seconds": None}
        archived.add(entry["name"])
        if not (entry.get("authors") or {}).get("models"):
            blocked_authors[entry["name"]] = [coordinator.UNKNOWN_AUTHORS]
        return ({k: v for k, v in entry.items() if k not in ("text", "authors")}
                | {"authors": (entry.get("authors") or {}).get("models") or []})

    for entry in coordinator.archived_versions(base, key, taken, prefix="arch/"):
        if entry.get("excluded"):
            record["archived"].append({k: entry.get(k) for k in ("name", "sha256", "label", "excluded")})
            continue
        if combined.enabled(base) and (entry.get("authors") or {}).get("models") and (
                bar := recorded_bar(base, key, entry["sha256"], pin["sha256"] if control else None)):
            record["archived"].append({k: entry.get(k) for k in ("name", "sha256", "label")} | {"excluded": bar})
            continue
        if planned is not None and entry["sha256"] not in planned:  # issue 13: deferred, still awaiting qualification
            unplanned[entry["sha256"]] = DEFER_UNPLANNED
            record["historical"].append({"sha256": entry["sha256"], "name": entry["name"], "deferred": DEFER_UNPLANNED})
            record["archived"].append({k: entry.get(k) for k in ("name", "sha256", "label")}
                                      | {"outcome": "deferred", "why": DEFER_UNPLANNED})
            waiting[entry["name"]] = {"sha256": entry["sha256"], "archived": entry}
            continue
        record["historical"].append(join_archived(entry))
    for sha in sorted(set(planned or ()) & set(same)):  # plan task 9: a planned archive that duplicates a contender
        if not any(r.get("sha256") == sha for r in record["historical"]):
            record["historical"].append({"sha256": sha, "duplicate": True, "same_as": same[sha]})
    save()

    # 3. The contenders' texts and measured development times (the time check follows in 3b, once the cases are known;
    #    cases are never dropped).
    workers = max(1, int(base.run.get("workers", 2)))
    texts: dict[str, str] = {}
    for label, entry in (candidates | apart).items():
        cand = Candidate.from_dict(json.loads((run_dir / entry["track"] / "solutions" / entry["candidate"] /
                                               "candidate.json").read_text()))
        texts[label] = engine.compose(cand.solver, cand.strengthening)
        entry["_cand"] = cand
        entry["dev_seconds"] = _dev_seconds(run_dir / entry["track"], entry["candidate"])
    if control is not None:
        texts[CONTROL] = control["text"]
    for name, entry in historical.items():
        texts[name] = entry["text"]

    # 4. The scored suites both tracks' A5 froze before search, opened now; a missing or used one is drawn fresh.
    ctx = Context(run_dir=folder, settings=base, python=python, budget=Budget({"a5": 0}, deadline), log=log,
                  workers=workers, kit_runs=kit_runs(run_dir, names))
    run = coordinator._Run(problem, ctx, state=coordinator.load_state(folder) or coordinator.new_state(problem.slug, FINAL))
    store = run.suite_store
    scored: list[Case] = []
    names_taken: set[str] = set()
    record["evidence"]["suites"] = []
    for n in sources:
        run_key = f"{problem.slug}/{run_dir.name}/{n}"
        for kind in suites.SCORED_KINDS:
            found = store.available(kind, run=run_key, track=n)
            source = "frozen before search"
            if found is None and kits.get(n) is not None:
                tctx = Context(run_dir=run_dir / n, settings=settings[n], python=python, budget=Budget({"a5": 0}, deadline),
                               log=log, workers=workers, kit_runs=kit_runs(run_dir, names))
                drawn, info = _draw(problem, kits[n], tctx, kind, states[n])
                members = run.freeze_suite(kind, drawn, info, purpose="the paired run's common comparison") if drawn else []
                found = (store.suite(members[0].expected["suite_id"]), members) if members else None
                source = "drawn fresh at finalize (no unexposed suite of the track)"
            if found is None:
                record["evidence"]["suites"].append({"track": n, "kind": kind, "suite": None, "why": "none available"})
                continue
            suite, cases = found
            kept = [c for c in cases if c.name not in names_taken]
            names_taken |= {c.name for c in kept}
            scored += kept
            record["evidence"]["suites"].append({"track": n, "kind": kind, "suite": suite["id"], "cases": len(kept),
                                                 "source": source, "generator": (suite.get("generator") or {}).get("version")})
    gates: list[Case] = list(problem.public)
    for n in sources:
        kit = kits.get(n)
        if kit is None:
            continue
        for c in kit.tiny:
            gates.append(Case(f"{short(n).lower()}-{c.name}", c.path, c.time_limit, c.kind, c.reference, c.expected))
    # Issue 07: the ONE required regression list (both kits and the registry's suite, by canonical content, unique
    # ids), resolved once here and passed as the same object to C5 (natively and in Docker) and to a rollback's recheck
    kit_list = [(n, kits[n]) for n in sources if kits.get(n) is not None]
    if combined.TEAM in names:
        from fora import team_evidence

        # what A6 and A5 found during development; a damaged list holds every nominee (portfolio_audit)
        kit_list += [(combined.TEAM, kit) for kit in [team_evidence.required_kit(run_dir)] if kit is not None]
    reserved = {c.name for c in gates}  # kept: a refresh before C5 resolves the same ids (experiment_coverage)
    required = coordinator.required_regressions(problem, base, kit_list, reserved=reserved)
    run.regression_kits, run.required_base = kit_list, required
    record["evidence"]["required_regressions"] = {k: required[1].get(k) for k in (
        "count", "digest", "inputs_digest", "problems", "registry", "cases")}
    gates += [c for c in required[0] if (c.expected or {}).get("feasible") is not False]
    cases = run.labelled([*gates, *scored])
    sealed = {c.name for c in scored}
    record["evidence"]["cases"] = {"scored": {VALIDATION: sum(c.kind == VALIDATION for c in cases),
                                              ADV_VALIDATION: sum(c.kind == ADV_VALIDATION for c in cases)},
                                   "gates": sum(c.kind not in suites.SCORED_KINDS for c in cases)}
    policy = promotion_policy(base)
    plan = selection.plan(cases, policy)

    # 3b. The time check (issue 13): every contender, the historical ones included, the required regressions,
    #     repeats, retries and C5 with Docker; reduced by the rule declared at launch (budget.json) BEFORE any validation
    #     case runs, or held. The guaranteed fallback chain keeps its own reserve when nothing is eligible. The need is
    #     calibrated as the reserve was (budget.json calibration, CALIBRATION_RULE), never above the pessimistic model;
    #     when the planned shortlist fits with time to spare, the deferred historical versions are admitted by the rule
    #     declared at launch (budget.json admission_rule, ADMISSION_RULE).
    seconds = {label: entry.get("dev_seconds") for label, entry in candidates.items()}
    seconds[CONTROL] = budget.get("incumbent_public_seconds")
    for name, entry in historical.items():
        seconds[name] = entry.get("public_seconds")
    regressions = sum(1 for c in cases if c.kind == REGRESSION)
    fallback_s = 0.0 if control else 60.0 * float(selection.section(base, "fallback").get("reserve_minutes", 10))
    calibration = budget.get("calibration") if (budget.get("calibration") or {}).get("used") else None
    # REFERENCE_RULE: the pinned incumbent was suspended (at its qualification or during the run; no longer eligible
    # now): its readable pinned bytes may be measured on the scored cases with spare time. A diagnostic cannot
    # remove a candidate or hold the comparison. The actual remaining time is checked again in 5b.
    reference = pinned_ok and control is None and pin.get("sha256") in (view.get("suspended") or {})
    reference_cases = sum(1 for c in cases if c.kind in suites.SCORED_KINDS) if reference else 0
    reference_need = reference_cost(base, problem, measured=budget.get("incumbent_public_seconds"),
                                    scored=reference_cases, repeat_cases=len(plan["repeat"]), regressions=regressions,
                                    policy=policy, workers=workers, calibration=calibration) if reference else None

    count_reference = reference

    def need(labels: list[str], *, calibrated: bool = True) -> float:
        return final_need(labels, seconds=seconds, settings=base, problem=problem, cases=len(cases),
                          repeat_cases=len(plan["repeat"]), regressions=regressions, policy=policy, workers=workers,
                          calibration=calibration if calibrated else None, reference_cases=reference_cases if count_reference else 0,
                          reference_seconds=budget.get("incumbent_public_seconds"))

    def left() -> float:
        return deadline - time.time() - fallback_s

    def development(label: str) -> tuple:
        return development_rank(candidates[label])

    nominees = sorted(candidates, key=development, reverse=True)  # best development evidence first
    older = list(historical)  # registry.contenders order: eligible (most recent first), then qualified
    contenders = ([CONTROL] if control else []) + nominees + older
    before = list(contenders)
    while need(contenders) > left():
        if count_reference:
            count_reference = False
            continue
        if len(nominees) > 1 or (nominees and older):
            dropped = nominees.pop() if len(nominees) > 1 else older.pop()
        elif len(older) > 1:
            dropped = older.pop()
        else:
            break
        rule = (f"the lowest development evidence (gain {development(dropped)[0]})" if dropped in candidates
                else "the most recently imported archived candidate (it stays awaiting qualification)"
                if dropped in archived else "the longest-eligible historical version")
        record["reductions"].append({"dropped": dropped, "why": f"{need(contenders):.0f} s needed, {left():.0f} s "
                                     f"left: {rule} leaves before validation opens"})
        contenders.remove(dropped)
    # The admission rule (reviewer P0, 22 December): the unused nominee slots and the spare time go to the deferred
    # historical versions, in rotation order, one at a time while the comparison with each still fits; the first that
    # does not fit ends it. Only a budget that declared the rule at launch admits (the protocol is frozen there).
    admitted: list[dict] = []
    admission: dict = {"declared": bool(budget.get("admission_rule")), "waiting": len(waiting),
                       "slots": {"nominees_reserved": (budget.get("contenders") or {}).get("nominees"),
                                 "nominees_shortlisted": len(candidates),
                                 "historical_reserved": (budget.get("contenders") or {}).get("historical"),
                                 "historical_planned_present": len(historical)}}
    fits_now = not contenders or need(contenders) <= left()
    if not waiting:
        admission["why"] = "no deferred historical version"
    elif not admission["declared"]:
        admission["why"] = "the launch budget declares no admission rule (prepared before it existed): none admitted"
    elif record["reductions"] or not fits_now:
        admission["why"] = "no spare time: the planned shortlist itself needed the declared reduction or does not fit"
        for item in waiting.values():
            unplanned[item["sha256"]] = f"{DEFER_UNPLANNED}; not admitted at finalize: {admission['why']}"
    else:
        admission["spare_s"] = round(left() - (need(contenders) if contenders else 0.0), 1)
        try:  # ROTATION on the key's record as it stands (this run's own deferrals were recorded at launch)
            order = admission_order(budget, deferred_record(base, key), [w["sha256"] for w in waiting.values()])
        except Exception:  # noqa: BLE001 - unreadable record: the registry's listing order
            order = [w["sha256"] for w in waiting.values()]
        by_sha = {w["sha256"]: name for name, w in waiting.items()}
        admission["order"] = [by_sha[sha] for sha in order]
        stop = None
        for sha in order:
            name = by_sha[sha]
            item = waiting[name]
            if stop is not None:
                unplanned[sha] = f"{DEFER_UNPLANNED}; not admitted at finalize: {stop['name']} came first in the " \
                                 "rotation and did not fit"
                continue
            if "archived" in item:
                entry = item["archived"]
            else:
                try:
                    entry = eligible_entry(sha, item.get("info"))
                except (OSError, UnicodeDecodeError, registry.Refused) as error:
                    why = f"{type(error).__name__}: {error}"
                    admission.setdefault("skipped", []).append({"name": name, "sha256": sha, "why": why})
                    unplanned[sha] = f"{DEFER_UNPLANNED}; not admissible at finalize: unreadable bytes ({why})"
                    continue
            seconds[name] = entry.get("public_seconds")  # recorded public seconds; an archived one: None
            needed, spare = need([*contenders, name]), left()
            if count_reference and needed > spare:
                count_reference = False
                needed = need([*contenders, name])
            if needed > spare:
                stop = {"name": name, "sha256": sha, "need_s": round(needed, 1), "left_s": round(spare, 1)}
                unplanned[sha] = (f"{DEFER_UNPLANNED}; not admitted at finalize: the comparison with it would need "
                                  f"{needed:.0f} s, {spare:.0f} s left (the admission rule)")
                continue
            if "archived" in item:
                row = join_archived(entry)
                record["archived"] = [r for r in record["archived"]  # its "deferred" row: settled after the decision
                                      if not (r.get("sha256") == sha and r.get("outcome") == "deferred")]
            else:
                taken.add(sha)
                historical[name] = entry
                row = {k: v for k, v in entry.items() if k != "text"}
            texts[name] = entry["text"]
            contenders.append(name)
            unplanned.pop(sha, None)
            del waiting[name]
            note = {"name": name, "sha256": sha, "kind": "archived" if "archived" in item else "eligible",
                    "need_s": round(needed, 1), "left_s": round(spare, 1)}
            admitted.append(note)
            joined = row | {"admitted": "at finalize by the admission rule (budget.json admission_rule)"}
            record["historical"] = [joined if r.get("sha256") == sha and r.get("deferred") else r
                                    for r in record["historical"]]
        admission["stopped"] = stop
        admission["why"] = f"{len(admitted)} admitted" + (
            f"; stopped at {stop['name']}: {stop['need_s']:.0f} s needed, {stop['left_s']:.0f} s left" if stop else "")
    for row in record["historical"]:  # the final reason of every version still deferred (deferred.json gets the same)
        if row.get("deferred") and row.get("sha256") in unplanned:
            row["deferred"] = unplanned[row["sha256"]]
    for row in record["archived"]:
        if row.get("outcome") == "deferred" and row.get("sha256") in unplanned:
            row["why"] = unplanned[row["sha256"]]
    if count_reference and need(contenders) > left():
        count_reference = False
    held = bool(contenders) and need(contenders) > left()
    record["time_check"] = {"rule": budget.get("reduction_rule") or REDUCTION_RULE, "before": before,
                            "after": contenders, "need_s": round(need(contenders), 1) if contenders else 0.0,
                            "left_s": round(left(), 1), "fallback_reserve_s": fallback_s, "held": held,
                            "historical_reserved": (budget.get("contenders") or {}).get("historical"),
                            "calibrated": calibration is not None,
                            "pessimistic_need_s": (round(need(contenders, calibrated=False), 1)
                                                   if contenders and calibration is not None else None),
                            "case_runs": len(cases) + policy.repeats * len(plan["repeat"]),
                            "admission_rule": budget.get("admission_rule"), "admitted": admitted,
                            "admission": admission,
                            "reference": {"counted": count_reference, "cases": reference_cases, "rule": REFERENCE_RULE,
                                          "deferred": "only with spare time beside C5 and fallback" if reference and
                                          not count_reference else None,
                                          "sha256": pin.get("sha256") if reference else None,
                                          "seconds": reference_need},
                            "at": _now()}
    save()

    # 5. ONE comparison under fora.selection (the control is the incumbent; without one, the no-incumbent rule).
    def measure(name: str, batch: list[Case], label: str, seed: int | None, *, cutoff: float | None = None):
        text = engine.seeded(texts[name], seed) if seed is not None else texts[name]
        report = engine.evaluate(text, batch, slug=problem.slug, python=python, checker=run.checker, workers=workers,
                                 keep=folder / "runs" / name.replace("/", "-") / label,
                                 **({"deadline": cutoff} if cutoff is not None else {}))
        run.exposed(batch, report, label=f"paired-{name}-{label}",
                    candidate=((candidates | apart).get(name) or {}).get("candidate")
                    or (historical.get(name) or {}).get("candidate") or pin.get("candidate_id") or name)
        return report

    record["contenders"] = contenders
    invalid = list(required[1].get("problems") or []) + required_list.verify(*required)
    if invalid:
        held = True
    if held:  # nothing runs: the suites stay unopened (a decision without runs retires none of them)
        decision = {"outcome": selection.HOLD, "winner": None, "ranking": [], "rows": {}, "suspend": None,
                    "why": f"hold: insufficient time for the common comparison and C5 even after the declared reduction "
                           f"({record['time_check']['need_s']:.0f} s needed for {contenders}, "
                           f"{record['time_check']['left_s']:.0f} s left); no validation case was run",
                    "plan": plan, "runs": {}, "profiles": {}, "blockers": {}, "incumbent_failures": [],
                    "settings": policy.record()}
        if invalid:
            decision["why"] = "required regression evidence unavailable: " + " / ".join(invalid)[:600]
    elif contenders:
        decision = selection.head_to_head(contenders, cases, measure, incumbent=CONTROL if control else None,
                                          direction=problem.direction, policy=policy, sealed=sealed,
                                          seeded={n: selection.takes_seed(texts[n]) for n in contenders},
                                          extra_blockers={n: b for n, b in blocked_authors.items() if n in contenders},
                                          shas={n: releases.sha256(texts[n]) for n in contenders},
                                          protocol=coordinator.protocol_digest(base), label="paired")
    else:
        decision = {"outcome": selection.UNRESOLVED, "winner": None, "ranking": [], "rows": {}, "why": "no contender",
                    "suspend": None, "plan": plan, "runs": {}, "profiles": {}, "blockers": {}, "incumbent_failures": []}

    # 5b. Measure before replacing: the pinned incumbent suspended during this run (at its pin qualification, by a
    #     track, or by this very comparison) as a NON-COMPETING reference. The no-incumbent rule adopts the winner
    #     without claiming an improvement, so without it nobody learns whether the replacement is worse on ordinary
    #     instances than the solver it replaces (StockSim, 22 December: the replacement scored worse on the hidden
    #     instances than the suspended solver, which failed only one very large adversarial case by writing an answer
    #     over the 16 MiB limit). Its pinned bytes run on the decision's SCORED cases only (it is no gate subject),
    #     under the decision's repeat schedule, seeds and retries, in a measurement of its own: the contenders'
    #     attempts, gates and ranking are exactly those of the comparison, and the reference can never win or be
    #     released. A control this comparison suspended was measured with the contenders: its profile is the reference.
    #     Each contender's ordinary and combined scores are set against it (selection.against_reference: judge()'s
    #     gain, noise and required margin); one worse on ordinary validation by more than that margin is FLAGGED
    #     (quality_regression, carried into the registry's publication or fallback note and the package manifest),
    #     never blocked: the suspended solver genuinely fails a blocking case. Plan task 5: the reference needs the same
    #     completeness as a contender: a scored case either side could not measure completely after the retries, or a
    #     skipped reference, gives "insufficient evidence" with the missing cases or the reason, and no warning (never
    #     one built on unequal denominators).
    ref_profile, reference, against, notes = None, None, {}, {}
    adopting = decision.get("outcome") in (selection.FIRST, selection.FALLBACK) and bool(decision.get("profiles"))
    if adopting and control is not None and decision.get("suspend") == CONTROL and CONTROL in decision["profiles"]:
        ref_profile = decision["profiles"][CONTROL]
        reference = {"name": CONTROL, "source": "the comparison's control, suspended by it: measured with the contenders",
                     "suspended": f"failed {selection.alias(decision.get('incumbent_failures') or [], sealed)} here",
                     "comparison": "measured"}
    elif adopting and control is None and pin.get("sha256") and pin["sha256"] in view["suspended"] and not pinned_ok:
        reference = {"name": REFERENCE, "suspended": (view["suspended"][pin["sha256"]] or {}).get("why"),
                     "source": "the pinned bytes (non-competing)", "comparison": "unavailable",
                     "evidence": selection.INSUFFICIENT,
                     "skipped": "the pinned bytes are missing or no longer match the pinned SHA-256: the reference "
                                "cannot run, so no comparison against it is available"}
    elif adopting and control is None and pinned_ok and pin["sha256"] in view["suspended"]:
        reference = {"name": REFERENCE, "suspended": (view["suspended"][pin["sha256"]] or {}).get("why"),
                     "source": "the pinned bytes, measured apart on the comparison's scored cases (non-competing)"}
        cost = reference_seconds(base, problem, measured=budget.get("incumbent_public_seconds"),
                                 scored=len(plan["scored"]), repeat_cases=len(plan["repeat"]),
                                 regressions=len(required[0]), policy=policy, workers=workers, calibration=calibration)
        cutoff = deadline - fallback_s - cost["c5_s"]
        spare = cutoff - time.time()
        reference["seconds"] = cost | {"spare_s": round(spare, 1)}
        if spare < cost["reference_s"]:
            reference["skipped"] = (f"insufficient time: the reference needs {cost['reference_s']:.0f} s and only "
                                    f"{max(0.0, spare):.0f} s are left beside C5 and the fallback reserve")
            reference["evidence"] = selection.INSUFFICIENT
            reference["comparison"] = "unavailable"
        else:
            texts[REFERENCE] = Path(pin["path"]).read_text()
            measured_ref, interrupted = noncompeting(REFERENCE, cases, measure, cutoff=cutoff, plan_=plan,
                                                     direction=problem.direction, policy=policy,
                                                     seeded=selection.takes_seed(texts[REFERENCE]),
                                                     label="paired-reference")
            if interrupted:
                reference.update(comparison="unavailable", evidence=selection.INSUFFICIENT,
                                 skipped="reference interrupted to preserve the C5 and fallback reserves")
            else:
                reference["comparison"] = "measured"
                ref_profile = measured_ref["profile"]
            reference |= {"incomplete": selection.alias(sorted({c for _, c in measured_ref["incomplete"]}), sealed),
                          "retried": len(measured_ref["retried"])}
    if reference is not None:
        reference |= {"sha256": pin["sha256"], "version": pin.get("version")}
        if ref_profile is not None:
            against = {n: selection.against_reference(decision["profiles"][n], ref_profile, policy, sealed)
                       for n in contenders if n != CONTROL and n in decision["profiles"]}
            notes = {releases.sha256(texts[n]): quality_note(n, a, pin["sha256"]) for n, a in against.items()
                     if a[selection.QUALITY_REGRESSION]}
            reference |= {k: ref_profile.get(k) for k in ("Q", "V", "A", "worst", "margin", "noise", "failures",
                                                          "timeouts", "unmeasured")} | {"contenders": against}
            complete = bool(against) and all(a.get("evidence") == "complete" for a in against.values())
            reference["evidence"] = "complete" if complete else selection.INSUFFICIENT
    record["reference"] = reference
    # 5c. A combined run's candidates set apart (set_apart): measured like the reference of 5b on the same scored
    #     cases, before the decision retires the suites, with the time C5 and the fallback do not need. Labelled
    #     evidence only: none enters the ranking, a gate, C5 or the registry.
    for label in sorted(apart, key=lambda name: development_rank(apart[name]), reverse=True):
        apart[label]["measured"] = {"competing": False, "skipped": "the comparison measured nothing"}
        if CONTROL not in (decision.get("profiles") or {}):
            if decision.get("profiles"):
                apart[label]["measured"]["skipped"] = "no eligible incumbent was measured to set it against"
            continue
        cost = reference_cost(base, problem, measured=apart[label]["dev_seconds"], scored=len(plan["scored"]),
                              repeat_cases=len(plan["repeat"]), regressions=len(required[0]), policy=policy,
                              workers=workers, calibration=calibration)
        cutoff = deadline - fallback_s - cost["c5_s"]
        if cutoff - time.time() < cost["reference_s"]:
            apart[label]["measured"]["skipped"] = (f"insufficient time: {cost['reference_s']:.0f} s needed, "
                                                   f"{max(0.0, cutoff - time.time()):.0f} s left beside C5")
            continue
        found, interrupted = noncompeting(label, cases, measure, cutoff=cutoff, plan_=plan,
                                          direction=problem.direction, policy=policy,
                                          seeded=selection.takes_seed(texts[label]), label="paired-apart")
        if interrupted:
            apart[label]["measured"]["skipped"] = "interrupted to preserve C5's time"
            continue
        apart[label]["measured"] = {"competing": False} | {k: found["profile"].get(k) for k in (
            "Q", "V", "A", "worst", "margin", "noise", "failures", "timeouts", "unmeasured")} | {
            "against_incumbent": selection.against_reference(found["profile"], decision["profiles"][CONTROL], policy,
                                                             sealed)}
    if apart:
        record["apart"] = [{k: v for k, v in entry.items() if k != "_cand"} for entry in apart.values()]
    record["rotation"] = rotate_after(base, key, f"{problem.slug}/{run_dir.name}", historical, contenders,
                                      ran=bool(contenders) and not held, reductions=record["reductions"],
                                      unplanned=unplanned, decision=decision,  # issue 13: carried forward
                                      duplicates={r["sha256"]: r["same_as"] for r in record["historical"]
                                                  if r.get("duplicate") and r.get("same_as")})
    drift = invalid or required_list.verify(*required)
    if drift:
        # Retire the opened suites through the normal decision path, without
        # suspending, qualifying or publishing from changed measurements.
        why = "required regression evidence unavailable: " + " / ".join(drift)[:600]
        decision.update(outcome=selection.HOLD, winner=None, suspend=None, fallback=None, why=why)
        record["release"] = {"outcome": "hold", "passed": False, "published": False, "hold": [why],
                             "why": why, "skipped": "held before C5"}
        record["evidence"]["required_hold"] = drift
    if decision.get("suspend") and control is not None:
        failing = [c for c in cases if c.name in decision["incumbent_failures"]]
        run.suspend_hash(pin["sha256"], "confirmed feasibility failure in the paired run's common comparison on "
                         f"{selection.alias(decision['incumbent_failures'], sealed)}", witnesses=failing,
                         candidate=pin.get("candidate_id"))
    # Issue 03: each archived candidate measured here is qualified (every gate passed, authorship established),
    # suspended (a confirmed feasibility failure) or recorded with its reason, whether or not it wins.
    settled = run.settle_archived(decision, cases, {n: historical[n] for n in archived}, sealed=sealed,
                                  label="paired run's common comparison", required=required) if not drift else []
    record["archived"] += settled
    qualified_now = {r["name"] for r in settled if r["outcome"] == "qualified"}
    shas = {n: releases.sha256(texts[n]) for n in contenders}
    measured = measured_by(decision)  # the contenders it really measured (a held decision: none)
    decision_record = run.record_decision(
        decision, kind="paired", contenders=shas, incumbent=CONTROL if control else None, cases=cases,
        extra={"run": f"{problem.slug}/{run_dir.name}", "experiment": pin["experiment"]["id"],
               "shortlist": [c for c in contenders if c != CONTROL and c not in historical],
               "historical": [historical[n]["sha256"] for n in contenders if n in historical],
               "measured": [shas[n] for n in contenders if n in measured]}
        | ({"reference": {k: (reference or {}).get(k) for k in ("sha256", "Q", "V", "A")} | {"competing": False}}
           if ref_profile is not None else {}))
    run.sync_decisions()  # the suites retire with this decision (one comparison per suite)
    failing_scored = sorted({r.case for reps in (decision.get("observed") or decision.get("runs") or {}).values()
                             for rep in reps for r in rep.results
                             if r.case in sealed and selection.measured(r) and not r.ok})  # every attempt (issue 05)
    for entry in record["evidence"]["suites"]:  # failures are disclosed only now, after the decision
        if entry.get("suite") and failing_scored:
            members = {row["name"] for row in (store.suite(entry["suite"]) or {}).get("cases") or []}
            store.disclose(entry["suite"], sorted(members & set(failing_scored)))
    record["disclosed_after_decision"] = len(failing_scored)
    profiles = decision.get("profiles") or {}
    record["head_to_head"] = [{"name": n, "sha256": shas[n], **{k: (profiles.get(n) or {}).get(k) for k in (
        "Q", "V", "A", "worst", "margin", "noise", "failures", "timeouts", "unmeasured", "matched_mean")},
        "blockers": (decision.get("blockers") or {}).get(n), "verdict": ((decision.get("rows") or {}).get(n) or {}).get("why")}
        for n in contenders]
    # issue 05 and plan task 4: the comparison's trail of attempts, kept as a single track's comparison.json keeps it:
    # every unknown (a checker error, a missing row, host sleep) retried for every contender, the infrastructure
    # failures by cause, every attempt and the solver failures a retry re-measured; scored names as counts
    trail = decision.get("measurement") or {}
    record["measurement"] = {"retried": [dict(r, cases=selection.alias(list(r.get("cases") or []), sealed))
                                         for r in trail.get("retried") or []],
                             "incomplete": len(trail.get("incomplete") or []),
                             "infrastructure": dict(trail.get("infrastructure") or {}),
                             "attempts": list(trail.get("attempts") or []),
                             "superseded": list(trail.get("superseded") or [])}
    record["outcome"] = {k: decision.get(k) for k in ("outcome", "winner", "ranking", "why", "suspend")}
    record["report"] = decision.get("report")  # per-group scores, largest contributing family, repeat variability
    record["policy"] = policy.record() | {"repeat_cases": selection.alias([c.name for c in plan["repeat"]], sealed),
                                          "excluded": plan["excluded"]}
    save()

    # 6. C5 on the one winner and publication through the registry, atomic against the comparison's token (issue 08):
    #    the pin's token, carried through C5 into the publication. The experiment's OWN updates are the only ones
    #    allowed in between, recognised under the key's lock: this comparison's suspension of the control and its
    #    archived settlements, and a track of this run that suspended the pinned incumbent (verified against the
    #    track's own state, experiment_actors) with its witnesses; the token after them is the one C5 publishes
    #    against. Any other change requires a new comparison. The regression rows such a track added are faced by the
    #    winner before release: in the comparison's gates when they ran there, else in C5's refreshed required list
    #    (experiment_coverage; a row neither list holds keeps the release on hold).
    winner = decision.get("winner") if decision.get("outcome") in (selection.PROMOTE, selection.FIRST) else None
    if winner == CONTROL:
        winner = None
    release_record = None
    token = pin["token"]
    required_c5 = required  # the comparison's required list, refreshed below when the tracks added rows (issue 07)
    if winner is not None and winner in archived and winner not in qualified_now:
        why = next((r["why"] for r in settled if r["name"] == winner), "not qualified")
        record["decision"] = {"released": None, "outcome": "hold", "winner": winner,
                              "why": f"the archived candidate {winner} ranked first but was not qualified ({why}): it "
                                     "cannot be published; the incumbent stays"}
        winner = None
    if winner is not None:
        siblings = experiment_actors(run_dir, names, settings, states, pin, registry.view(base, key)["suspended"])
        token, record["token"] = coordinator.own_update_token(base, key, pin["token"], actor=run.actor,
                                                              sha=pin.get("sha256") or "",
                                                              archived={historical[n]["sha256"] for n in archived},
                                                              experiment=set(siblings["actors"]))
        record["token"]["tracks"] = siblings["tracks"]
        if token is None:
            record["decision"] = {"released": None, "outcome": "hold", "winner": winner,
                                  "why": f"the registry changed since the comparison's pin ({pin['token']} -> "
                                         f"{record['token']['token']}: {'; '.join(record['token']['foreign'])[:400]}): a "
                                         "new comparison is required on fresh evidence; the incumbent stays"}
            winner = None
        elif record["token"]["experiment_regressions"]:
            required_c5, coverage = experiment_coverage(problem, base, kit_list, required,
                                                        record["token"]["experiment_regressions"], reserved=reserved,
                                                        gated={c.name for c in cases})
            record["token"]["regressions"] = coverage
            if coverage["missing"]:
                record["decision"] = {"released": None, "outcome": "hold", "winner": winner,
                                      "why": f"the regression case(s) {coverage['missing']} a track of this run added "
                                             "with its suspension of the pinned incumbent are in neither the "
                                             "comparison's gates nor C5's required list: the winner cannot face them "
                                             f"before release ({'; '.join(coverage['problems'])[:300]})"}
                winner = None
    now = time.time()
    if winner is not None and run.within_round(now) < now:
        record["decision"] = {"released": None, "outcome": "hold", "winner": winner,
                              "why": f"the round ended before C5 of the winner {winner}: nothing is released after it"}
        winner = None
    note = notes.get(shas[winner]) if winner is not None else None  # 5b: a quality regression, flagged, never blocked
    if winner is not None and winner in historical:  # an earlier eligible version won: re-published (rechecked)
        record["decision"] = _republish(problem, base, key, historical[winner], decision, pin, kits, python=python,
                                        workers=workers, folder=folder, log=log, overrides=paired_overrides, root=root,
                                        deadline=deadline, control=control, token=token,
                                        decision_record=decision_record, required=required_c5, note=note)
        record["release"] = record["decision"].get("c5")
        winner = None
    if winner is not None:
        entry = candidates[winner]
        release_record = _c5(problem, run_dir, folder, entry, decision, pin, kits, overrides=paired_overrides,
                             root=root, python=python, log=log, deadline=deadline, control=control, token=token,
                             decision_record=decision_record, required=required_c5, note=note)
        record["release"] = release_record
        if release_record.get("passed") and release_record.get("published"):
            record["decision"] = {"released": winner, "candidate": entry["candidate"], "sha256": entry["sha256"],
                                  "track": entry["track"], "line": entry["line"], "variant": entry["variant"],
                                  "version": release_record.get("version"), "why": decision.get("why")}
        elif release_record.get("passed"):  # C5 passed but nothing was published: the registry moved, or unqualified
            record["decision"] = {"released": None, "outcome": "hold", "winner": winner,
                                  "why": f"the frozen winner {winner} passed C5 but was not published: "
                                         f"{str(release_record.get('why_kept'))[:500]}"}
        else:
            record["decision"] = {"released": None, "outcome": release_record.get("outcome") or "block",
                                  "why": f"the frozen winner {winner} did not pass C5: "
                                         f"{str(release_record.get('why'))[:400]}"
                                         + ("; the incumbent stays" if control and not decision.get("suspend") else "")}
    if record["decision"] is None:
        outcome = decision.get("outcome")
        if outcome == selection.HOLD:
            why = f"decision held: {decision.get('why')}"
        elif outcome == selection.KEEP:
            why = f"the incumbent {pin.get('version')} stays: {decision.get('why')}"
        else:
            why = f"no eligible solver: {decision.get('why')}"
            if not control:
                run.fallback(why)
        record["decision"] = {"released": None, "outcome": outcome, "kept": pin.get("version") if control and
                              outcome in (selection.KEEP, selection.HOLD) and not decision.get("suspend") else None,
                              "why": why}
    # 5b's evidence in the decision: the comparison winner's ordinary (V) and combined (Q) scores against the suspended
    # incumbent, and the quality_regression flag with its numbers when it is worse on ordinary validation by more than
    # the margin a promotion would have to clear (released or not: never a reason to block).
    best = decision.get("winner")
    if reference is not None and reference.get("skipped"):
        record["decision"]["reference"] = {"sha256": pin["sha256"], "skipped": reference["skipped"],
                                           "evidence": selection.INSUFFICIENT, "comparison": "unavailable"}
    elif best in against:
        shown = {k: against[best].get(k) for k in ("V", "Q", "A", "reference_V", "reference_Q", "reference_A", "gain",
                                                   "required", "noise", "evidence", "missing")}
        record["decision"]["reference"] = {"winner": best, "sha256": pin["sha256"], **shown}
        if against[best][selection.QUALITY_REGRESSION]:
            record["decision"][selection.QUALITY_REGRESSION] = {"winner": best, "against": pin["sha256"], **shown,
                                                                "note": notes[shas[best]]}

    # 6b. Decision 3: never unresolved. When nothing is eligible now, the best available solver is designated as the
    #     problem's fallback, every shortlisted solver compared under IDENTICAL conditions. The decision's own fallback
    #     ranking covers only its contenders, while the pool also holds the tracks' designated fallbacks, incumbents,
    #     baselines and candidates and the registry's records, so the chain measures the WHOLE pool together
    #     (coordinator._Run.chain -> rank_pool): the same public cases, the same regression cases (the comparison's
    #     required list: both kits and the registry's suite), the same fresh validation suites drawn from the tracks'
    #     generators when the time left holds them (fallback_suites), the same limits, and the same Docker replay of
    #     the leaders; rows from the comparison are never mixed with rows measured here. A contender 5b flagged
    #     carries its quality_regression note into the designation when it is chosen.
    if not drift and registry.view(base, key)["incumbent"] is None:
        extra = [{"name": n, "sha256": releases.sha256(texts[n]), "text": texts[n],
                  "candidate": (candidates.get(n) or historical.get(n) or {}).get("candidate"),
                  "origin": (candidates.get(n) or historical.get(n) or {}).get("origin"),
                  "source": "paired contender", **({"_cand": candidates[n]["_cand"]} if n in candidates else {})}
                 for n in contenders]
        ledger: dict = {}  # plan task 5: every hash of the pool accounted for (included, alias, excluded and why)
        pool = run.external_pool([run_dir / n for n in names], extra=extra, ledger=ledger)
        why = f"paired run {run_dir.name}: no eligible solver after the common comparison ({record['decision'].get('why')})"
        ranked = decision.get("fallback") if decision.get("outcome") == selection.FALLBACK else None
        if combined.enabled(base):
            run.reviewed = team_formulation(run_dir)
        chosen = run.chain(pool, why[:600], ranked=ranked, notes=notes, ledger=ledger, construct=combined.enabled(base),
                           validation=lambda: fallback_suites(problem, run, kits, list(sources), run_dir, settings,
                                                              states, python=python, deadline=deadline, workers=workers,
                                                              log=log))
        record["fallback"] = {k: chosen.get(k) for k in ("tier", "sha256", "name", "source", "candidate", "unresolved",
                                                         "ranking", "why", "registry", "registry_error", "reuse",
                                                         "pool_ledger", "designated", "not_designated")}
        if chosen.get("tier"):  # the chain's choice; a designation the registry refused is reported as such
            record["decision"]["fallback"] = {"tier": chosen["tier"], "sha256": chosen["sha256"], "name": chosen["name"],
                                              "designated": chosen.get("designated") is not False} | (
                {"why": f"not designated: {chosen.get('not_designated')}"} if chosen.get("designated") is False else {})
            flagged = next((n for n, a in against.items() if a[selection.QUALITY_REGRESSION]
                            and shas.get(n) == chosen["sha256"]), None)
            if flagged is not None:
                record["fallback"][selection.QUALITY_REGRESSION] = record["decision"]["fallback"][
                    selection.QUALITY_REGRESSION] = {"name": flagged, "note": notes[chosen["sha256"]]}

    # A comparison win alone is not release approval. Preserve its original
    # verdict alongside the final one when C5, C5A or publication holds.
    if record.get("report") and best and record["decision"].get("released") != best:
        report = copy.deepcopy(record["report"])
        entry = (report.get("challengers") or {}).get(best)
        if entry and entry.get("accepted"):
            entry["comparison"] = {k: entry.get(k) for k in ("accepted", "verdict", "why")}
            entry.update(accepted=False, verdict="held", why=record["decision"]["why"])
        report["release"] = dict(record["decision"])
        record["report"] = report

    # 7. The declared budget against what was used: calls per role and track, time, unused and reassigned compute.
    record["answered_final"] = answered_models(folder)
    record["budget"] = account(run_dir, names, budget, states, started=started)
    record[TIMING] = timing_record(record, problem=problem, settings=base, key=key, started=started,
                                   decision=decision_record)  # the calibration source of later plans (calibrate)
    record["seconds"] = round(time.time() - started, 1)
    save()
    log(f"paired: {record['decision'].get('released') and 'released ' + record['decision']['released'] or record['decision']['why']}")
    return record


def _republish(problem, base, key: dict, entry: dict, decision: dict, pin: dict, kits: dict, *, python: str,
               workers: int, folder: Path, log, overrides: dict, root, deadline: float, control: dict | None,
               token: str | None = None, decision_record: dict | None = None, required: tuple | None = None,
               note: str | None = None) -> dict:
    """An earlier ELIGIBLE version won the common comparison (amendment section 1): a winner like any other
    (section 5). Its EXACT bytes go through C5 (coordinator.historical_release: all public cases, the ONE required
    regression list of both kits and the registry's suite, a fresh final suite bound to these bytes, natively and in
    Docker) and the independent approval of the model OPPOSITE ITS AUTHORS (recovered from its registry record; the
    track whose A5 is of the other family reviews; authorship that cannot be established, or no opposite reviewer in
    the pair, holds). It is re-published through the registry atomically against the comparison's `token` (the pin's,
    after our own suspension of a failing control). A C5 failure keeps the eligible incumbent; no runner-up is ranked
    on the opened suite. `note`: a quality_regression note (finalize 5b), carried into the publication's "why"."""
    from fora import coordinator, tracks

    token = pin["token"] if token is None else token
    names = [n for n in kits if kits[n] is not None]
    if not names:
        return {"released": None, "outcome": "hold", "why": f"no A5 kit to verify the historical winner {entry['name']}"}
    found = coordinator.recorded_authors(base, key, entry["sha256"])
    if not found["models"]:
        return {"released": None, "outcome": "hold", "authorship": found,
                "why": f"the authorship of the historical winner {entry['name']} cannot be established from its registry "
                       "record: no independent reviewer can be chosen; the incumbent stays"}
    families = {tracks.family(m) for m in found["models"]}
    final_overrides = {**overrides, "run": {**overrides.get("run", {}), "paired_final": True}}
    chosen, tester = None, None
    if combined.enabled(base):  # whoever wrote it: both models approve what both wrote (coordinator.historical_release)
        approver, tester = final_reviewer(kits, found["models"], pin["experiment"]["pair"])
        chosen = (approver, tracks._load(final_overrides, approver, root))
    for n in names if chosen is None else ():
        rsettings = tracks._load(final_overrides, n, root)
        if not ({tracks.family(m) for m in rsettings.models("a5")} & families):
            chosen = (n, rsettings)
            break
    if chosen is None:
        return {"released": None, "outcome": "hold", "authorship": found,
                "why": f"no track's A5 is opposite the authors {found['models']} of the historical winner {entry['name']}: "
                       "no independent release review is possible in this pair; the incumbent stays"}
    n, rsettings = chosen
    tester = tester or n
    rsettings.extra = dict(rsettings.extra, track=None)  # the coordinator's final step: the shared registry
    why = f"{entry['name']}: {decision['outcome']} under the comparison rule: {decision.get('why')}" \
        + (f"; {note}" if note else "")
    result = coordinator.historical_release(
        problem, rsettings, folder / "historical" / entry["sha256"][:12], entry, kit=kits[tester], formulation=None,
        python=python, log=log, workers=workers, deadline=deadline, token=token,
        anchor=pin["sha256"] if control is not None and decision.get("outcome") == selection.PROMOTE else None,
        why=why, a5_calls=int(rsettings.tracks.get("cross_calls", 6)) * (2 if combined.enabled(base) else 1),
        regression_kits=[(m, kits[m]) for m in names if m != tester], decision=decision_record, authors=found["models"],
        required_base=required, kit_runs=kit_runs(folder.parent, kits))
    out = {"historical": True, "sha256": entry["sha256"], "reviewer_track": n, "authorship": found,
           "c5": {k: result.get(k) for k in ("passed", "outcome", "review", "approval", "gate", "hold", "docker",
                                             "final_stress", "public", "required_regressions", "qualification")}}
    if result.get("passed") and result.get("published"):
        log(f"paired: re-published the historical version {entry['sha256'][:12]} as {result.get('version')} after C5")
        return out | {"released": entry["name"], "version": result.get("version"), "why": decision.get("why")}
    if result.get("passed"):  # C5 passed, nothing published: the registry moved since the comparison, or unqualified
        return out | {"released": None, "outcome": "hold",
                      "why": f"the historical winner {entry['name']} passed C5 but was not published: "
                             f"{str(result.get('why_kept'))[:500]}"}
    return out | {"released": None, "outcome": result.get("outcome") or "block",
                  "why": f"the historical winner {entry['name']} did not pass C5: "
                         f"{str(result.get('why_kept') or result.get('why'))[:400]}"
                         + ("; the incumbent stays" if control and not decision.get("suspend") else "")}


def nominee_authors(track_dir: Path, entry: dict) -> list[str]:
    """The models that actually wrote a nominee: its review binding's author_models_used, else the author calls of its
    track (the binding of a C3 names only A3's models; the track's A1/A2 calls wrote the rest)."""
    from fora import tracks

    found: list[str] = []
    record = Path(track_dir) / str(entry.get("review_record") or "")
    binding = _read(record.with_name(record.stem + ".binding.json"), {}) if entry.get("review_record") else {}
    found += [str(m) for m in (binding or {}).get("author_models_used") or [] if m]
    roles = [r for author in ("A1", "A2", "A3", "A4", "A6") for r in tracks.author_roles(author)]
    found += [m for m in tracks.models_used(track_dir, roles) if m not in found]
    return list(dict.fromkeys(found))


def final_reviewer(kits: dict, authors: list[str], pair: dict) -> tuple[str, str]:
    """(approver, tester) of a combined run's winner: the verifier folder whose model leads its C5, of a family that did
    not write it when there is one (a solver both wrote has none: fora.changes.approve_mixed), and the folder whose kit
    is used, the approver's own unless that verifier is missing or defective."""
    from fora import tracks

    families = {tracks.family(m) for m in authors}
    approver = min(kits, key=lambda n: tracks.family(combined.models(pair, n)["a5"][0]) in families)
    if kits[approver] is not None:
        return approver, approver
    return approver, next((n for n in kits if kits[n] is not None), approver)


def _c5(problem, run_dir: Path, folder: Path, entry: dict, decision: dict, pin: dict, kits: dict, *, overrides: dict,
        root, python: str, log, deadline: float, control: dict | None, token: str | None = None,
        decision_record: dict | None = None, required: tuple | None = None, note: str | None = None) -> dict:
    """C5 of the one frozen winner (fora.coordinator._Run.release) under its track's model map: the deterministic
    checks on the ONE required regression list (the registry's suite and BOTH tracks' kits), a fresh final suite bound
    to it, Docker replay; then the independent approval by its track's A5, the model opposite its authors (the
    authors recovered from its track); then publication against the comparison's `token` (issue 08: any registry
    change since the comparison holds it). `decision_record` qualifies a first release (issue 10). `note`: a
    quality_regression note (finalize 5b) appended to the "why" that becomes the publication's note in the registry."""
    from fora import coordinator, tracks

    n = entry["track"]
    cand: Candidate = entry["_cand"]
    authors = nominee_authors(run_dir / n, entry)
    approver, tester = (n, n) if n in kits else final_reviewer(kits, authors, pin["experiment"]["pair"])
    kit = kits.get(tester)
    if kit is not None:
        (folder / "a5_private").mkdir(parents=True, exist_ok=True)
        (folder / coordinator.KIT).write_text(json.dumps(kit.to_dict(), indent=2))
        seed_file = folder / "a5_private" / "state.json"
        state_seed = _read(seed_file, {}) or {}
        state_seed.setdefault("seed", int(releases.sha256(f"{problem.slug}/{run_dir}/final/{time.time()}")[:8], 16) % 1_000_000)
        seed_file.write_text(json.dumps(state_seed))
        for sub in ("suites",):  # A5's suite generators (the typical case of the final suite)
            source = run_dir / tester / "a5_private" / sub
            if source.is_dir() and not (folder / "a5_private" / sub).exists():
                import shutil

                shutil.copytree(source, folder / "a5_private" / sub, ignore=shutil.ignore_patterns("draw-*", "final-*"))
    formulation = run_dir / n / coordinator.FORMULATION
    line = ((coordinator.load_state(run_dir / n).get("paired") or {}).get("lines") or {}).get(entry["line"]) or {}
    if entry["line"] == "incumbent" and not line.get("migrated") and pin.get("formulation"):
        formulation = Path(pin["formulation"])  # the incumbent copy's own reviewed formulation, recovered at the pin
    if formulation.is_file():
        (folder / coordinator.FORMULATION).write_text(formulation.read_text())
    # the nominee's independent review (C2/C3/C4 in its track) travels with the bytes into the registry record
    shown = []
    source = run_dir / n / str(entry.get("review_record") or "")
    if entry.get("review_record") and source.is_file():
        (folder / "reviews").mkdir(parents=True, exist_ok=True)
        stem = f"{short(n)}-{entry['line']}-{source.stem}"
        (folder / "reviews" / f"{stem}.json").write_text(source.read_text())
        binding = source.with_name(source.stem + ".binding.json")
        if binding.is_file():
            (folder / "reviews" / f"{stem}.binding.json").write_text(binding.read_text())
        shown.append(f"reviews/{stem}.json")
    final_overrides = {**overrides, "run": {**overrides.get("run", {}), "paired_final": True}}
    rsettings = tracks._load(final_overrides, approver, root)
    rsettings.extra = dict(rsettings.extra, track=None)  # the coordinator's final step: the shared registry
    calls = int(rsettings.tracks.get("cross_calls", 6)) * (2 if combined.enabled(rsettings) else 1)  # one per approver
    rctx = Context(run_dir=folder, settings=rsettings, python=python, workers=int(rsettings.run.get("workers", 2)),
                   log=log, budget=Budget({"a5": calls}, rounds.capped(rounds.declared(rsettings),
                                                                       max(deadline, time.time() + 600))),
                   kit_runs=kit_runs(run_dir, kits))
    state = coordinator.load_state(folder) or coordinator.new_state(problem.slug, FINAL)
    state["phase"] = FINAL
    why = f"{entry['name']}: {decision['outcome']} under the comparison rule: {decision.get('why')}" \
        + (f"; {note}" if note else "")
    rrun = coordinator._Run(problem, rctx, state)
    state["incumbent"] = rrun.entry(cand, verified=True, released=False, checkpoint="paired", why=why, track=n,
                                    line=entry["line"], variant=entry["variant"])
    for record in shown:
        state.setdefault("history", []).append({"time": _now(), "phase": FINAL, "stage": "paired", "event": "nominee review",
                                                "subject": cand.id, "record": record})
    coordinator.save_state(folder, state)
    if control is not None and decision.get("outcome") == selection.PROMOTE:
        rrun.anchor = (CONTROL, pin.get("candidate_id"), pin["sha256"])
        rrun.comparison = {"winner": cand.id}
        rrun.decision = {"outcome": selection.PROMOTE}
        rrun.winner_why = why
    rrun.pinned_token = pin["token"] if token is None else token
    rrun.regression_kits = [(m, kits[m]) for m in kits if m != tester and kits[m] is not None]
    rrun.required_base = required  # the comparison's required list, ids resolved once (issue 07)
    rrun.author_models = authors or None
    if combined.enabled(rsettings):
        rrun.accepted = changes.team_coverage(run_dir / n, entry["sha256"], pin)
        rrun.author_models = list(rrun.accepted.models) or None
    if "parent" in entry:  # plan task 8: the approval must bind the parent the nomination recorded
        rrun.parent_expected = (True, entry["parent"])
    rrun.qualification = decision_record
    result = rrun.release(grace=True)
    return {k: v for k, v in result.items() if not k.endswith("_obj")}


def account(run_dir: Path, names: list[str], budget: dict, states: dict, *, started: float) -> dict:
    """Declared against used: calls per role and track (and the final step), wall clock, unused and reassigned."""
    out: dict = {"declared": {k: budget.get(k) for k in ("compute_minutes", "reserve_s", "deadline", "tracks_deadline",
                                                           "calls_total")}, "tracks": {}}
    for n in names:
        rec = (states.get(n) or {}).get("paired") or {}
        declared = (budget.get("tracks") or {}).get(n, {}).get("calls") or {}
        used = _calls_by_role(Path(run_dir) / n)
        lines = rec.get("lines") or {}
        reassigned = {tag: (line or {}).get("budget", {}).get("reassigned") for tag, line in lines.items()
                      if ((line or {}).get("budget") or {}).get("reassigned")}
        spare = [d for d in (states.get(n) or {}).get("search_decisions") or [] if d.get("spare")]
        clock = (states.get(n) or {}).get("clock") or {}
        out["tracks"][n] = {"calls_declared": declared, "calls_used": used,
                            "calls_unused": {r: max(0, int(v) - used.get(r, 0)) for r, v in declared.items()},
                            "seconds_spent": clock.get("spent_s"), "closed": rec.get("closed"),
                            "line_budgets": {tag: (line or {}).get("budget") for tag, line in lines.items()},
                            "schedule": rec.get("schedule"),  # fora.track_lines: primary line, fresh-build boundary
                            "reassigned": reassigned,
                            "spare_to_selection": [{k: d.get(k) for k in ("line", "why")} for d in spare]}
    clock = rounds.clock(run_dir, budget)  # a paired run: the declared deadlines
    if budget.get("round"):
        out["clock"] = clock
        out["verifiers"] = {n: _calls_by_role(Path(run_dir) / n) for n in states if n not in names}
    out["final_calls"] = _calls_by_role(Path(run_dir) / FINAL)
    closed = [out["tracks"][n]["closed"] for n in names if out["tracks"][n]["closed"]]
    out["tracks_closed_at"] = max(closed) if closed else None
    out["tracks_unused_s"] = round(clock["tracks_deadline"] - max(closed), 1) if closed else None
    out["final_started"] = round(started, 3)
    out["final_used_s"] = round(time.time() - started, 1)
    out["unused_s"] = round(clock["deadline"] - time.time(), 1)
    out["reserve_used_share"] = round((time.time() - started) / max(1.0, float(budget["reserve_s"])), 3)
    return out


# ------------------------------------------------------------------------------------------- runner


def _run_finalize_process(slug: str, run_id: str, *, root: Path, python: str, data: str | None, sets: list[str],
                          out: Path, timeout: float) -> int:
    """`python -m fora.paired finalize` for one problem, output prefixed and saved, killed after `timeout`."""
    from fora import run as runner

    command = [sys.executable, "-m", "fora.paired", "finalize", slug, "--run-id", run_id, "--python", python]
    if data:
        command += ["--data", data]
    for item in sets:
        command += ["--set", item]
    code, how = runner.launch(command, root=root, out=out, prefix=f"[{slug}]", what="paired finalize", timeout=timeout)
    runner._say(f"[{slug}] paired finalize exited with code {code}"
                + {"watchdog": " (killed by the watchdog)", "interrupt": " (fora.run was interrupted)"}.get(how, ""))
    return code


def run_all(slugs: list[str], *, root: Path, settings, python: str, data: str | None, sets: list[str],
            concurrency: int, stamp: str, run_id: str | None = None) -> dict:
    """fora.run --paired (--combined: one team in place of the two tracks, scheduled by fora.round's waves): every
    problem's pin at launch; then per problem, when a slot is free for BOTH its tracks
    (fora.run.pipeline gangs), its ONE budget is declared (the clock starts there, so a problem waiting for a slot
    loses none of its search window) and both tracks start together (each its baseline then its improve phase, one
    coordinator process per phase); finalize runs as soon as both tracks have closed, on the slot of the last
    one. No barrier between problems. Returns the summary."""
    from fora import coordinator
    from fora import problem as problem_loader
    from fora import run as runner

    names = track_names(settings)
    mode = "combined" if combined.enabled(settings) else "paired"
    runs_dir = settings.runs_dir
    data_dir = Path(data).resolve() if data else settings.data_dir
    run_ids = {slug: run_id for slug in slugs} if run_id else runner.reserve_run_ids(runs_dir, slugs, stamp)
    pinned: dict[str, tuple] = {}
    protocol_held: dict[str, list[str]] = {}  # plan task 8: problems whose frozen protocol fails authentication
    for slug in list(slugs):
        problem = problem_loader.load(coordinator.problem_dir(data_dir, slug))
        folder = runs_dir / slug / run_ids[slug]
        try:
            # at launch: frozen with its launch record; on a resume: authenticated, never frozen again
            frozen = freeze_protocol(settings, problem, folder, sets=sets,
                                     log=lambda m, s=slug: runner._say(f"[{s}] {m}"))
            if frozen.get("integrity"):
                protocol_held[slug] = list(frozen["integrity"])
            kept = _read(folder / PIN, None)
            made = "combined" if ((kept or {}).get("experiment") or {}).get("mode") == "combined" else "paired"
            if kept and made != mode:
                raise ValueError(f"{folder.name} is a {made} run: resume it with --{made}")
            if isinstance(kept, dict) and kept.get("experiment"):  # queued and dispatched resumes retain the original pin
                runner._say(f"[{slug}] pin: resumed, the pin of {folder.name} stands "
                            f"({str(kept.get('sha256') or 'no incumbent')[:12]})")
                pinned[slug] = (problem, kept)
                continue
            if frozen.get("integrity") or (folder / BUDGET).exists() or (folder / DISPATCH).exists() or (folder / PIN).exists():
                protocol_held.setdefault(slug, []).append("cannot resume without the original pin")
                pinned[slug] = (problem, None)
                continue
            pinned[slug] = (problem, pin_incumbent(_launch_settings(settings, frozen), problem, folder, python=python,
                                                   log=lambda m, s=slug: runner._say(f"[{s}] {m}")))
        except Exception as error:  # noqa: BLE001 - one problem's pin never stops the others
            runner._say(f"[{slug}] could not pin the incumbent: {type(error).__name__}: {error}")
            slugs = [s for s in slugs if s != slug]
    by_waves = rounds.by_waves(settings)
    if mode == "combined":
        how = "every baseline phase before any improve phase" if by_waves else "each problem's phases in order"
        runner._say(f"Combined run {stamp}: one team per problem for {len(slugs)} problem(s), concurrency "
                    f"{concurrency} ({how}); experiment {combined.experiment(settings)['id']}")
    else:
        runner._say(f"Paired run {stamp}: tracks {names} x starting points {list(LINES)} for {len(slugs)} problem(s), "
                    f"concurrency {concurrency} (a problem starts when both its tracks can run; its budget starts "
                    f"then); experiment {combined.experiment(settings)['id']}")
    exits: dict[str, dict] = {slug: {} for slug in slugs}
    budgets: dict[str, dict] = {}

    def start(slug) -> bool:
        """The problem's one declared budget, from now: both its tracks start right after. A resumed run (its
        budget.json already declared: fora.run --paired --run-id after an interrupt or a crash) keeps it: the clock
        never restarts (resumed_budget)."""
        problem, pin = pinned[slug]
        try:
            folder = runs_dir / slug / run_ids[slug]
            if pin is None or (protocol_held.get(slug) and not (folder / BUDGET).is_file()):
                exits[slug]["protocol"] = "hold"
                runner._say(f"[{slug}] protocol: HOLD, no phase starts: " + "; ".join(protocol_held[slug]))
                return False
            kept = resumed_budget(folder)
            if kept is not None:
                budgets[slug] = kept
                window = max(0.0, rounds.clock(folder, kept)["tracks_deadline"] - time.time())
                runner._say(f"[{slug}] budget: resumed, the declared deadline stands: "
                            f"{window / 60:.1f} min left for the tracks "
                            f"(declared {(time.time() - float(kept['declared'])) / 60:.1f} min ago)")
                if kept.get("hold"):
                    exits[slug]["budget"] = "hold"
                # plan task 8: a resume authenticates the protocol against every launch reference before any phase
                _, problems = authenticate(folder, budget=kept)
                if problems:
                    protocol_held[slug] = problems
                if protocol_held.get(slug):
                    exits[slug]["protocol"] = "hold"
                    runner._say(f"[{slug}] protocol: HOLD, no phase starts: " + "; ".join(protocol_held[slug]))
                return True
            budgets[slug] = declare_budget(settings, problem, pin, folder)
        except ValueError as error:
            exits[slug]["budget"] = "hold"
            runner._say(f"[{slug}] budget: HOLD, no phase starts: {error}")
            return False
        except Exception as error:  # noqa: BLE001 - one problem's failure never stops the others
            runner._say(f"[{slug}] could not declare the budget: {type(error).__name__}: {error}")
            exits[slug]["budget"] = -1
            return False
        announce(budget=budgets[slug], log=lambda m: runner._say(f"[{slug}] {m}"))
        if budgets[slug].get("hold"):  # issue 13: neither track starts; finalize records it and keeps a solver
            exits[slug]["budget"] = "hold"
        return True

    def step(unit, phase) -> int:
        slug, name = unit
        budget = budgets[slug]
        folder = runs_dir / slug / run_ids[slug]
        track_dir = folder / name
        if budget.get("hold") or protocol_held.get(slug):  # issue 13: both tracks start with enough time or neither
            exits[slug][f"{name}:{phase}"] = "held"       # starts; plan task 8: never under an unauthenticated protocol
            return "held"
        state = _read(track_dir / coordinator.STATE, None)
        if isinstance(state, dict) and state.get("status") == "closed" and (state.get("paired") or {}).get("closed"):
            # a resume (--run-id) never relaunches a track that closed before the interrupt: its shortlist is final,
            # and running its phases again would spend the window and calls once more and replace that shortlist
            runner._say(f"[{slug}] track {name} closed before this resume: its {phase} phase is not launched again")
            exits[slug][f"{name}:{phase}"] = "closed"
            return "closed"
        window_end = rounds.clock(folder, budget)["tracks_deadline"]
        if window_end <= time.time():  # issue 13: an expired phase is never launched
            runner._say(f"[{slug}] the {phase} phase of track {name} is not launched: the tracks' window ended "
                        f"{time.time() - window_end:.0f} s ago")
            exits[slug][f"{name}:{phase}"] = "expired"
            return "expired"
        timeout = max(60.0, window_end - time.time()) + runner.WATCHDOG_SLACK_S
        try:
            code = runner.run_coordinator(slug, phase, root=root, run_id=f"{run_ids[slug]}/{name}", python=python,
                                          data=data, sets=[*sets, *track_sets(name, folder, budget)],
                                          out=track_dir / f"{phase}.out", timeout=timeout)
        except Exception as error:  # noqa: BLE001
            runner._say(f"[{slug}] could not run the {phase} phase of track {name}: {type(error).__name__}: {error}")
            code = -1
        finally:
            if mode == "combined":
                from fora import history
                history.capture(settings, slug, folder, runner._say)
        exits[slug][f"{name}:{phase}"] = code
        return code

    def finish(slug) -> int:
        budget = budgets[slug]
        folder = runs_dir / slug / run_ids[slug]
        if mode == "combined" and settled(settings, pinned[slug][0], folder):
            runner._say(f"[{slug}] the final step decided before this resume: its record stands "
                        f"(python -m fora.paired finalize {slug} --run-id {run_ids[slug]} compares again)")
            exits[slug]["finalize"] = "settled"
            return 0
        now = time.time()
        end = max(now + 600.0, rounds.clock(folder, budget)["deadline"])
        if mode == "combined":  # the chain may construct for its whole reserve, however late it starts (rescue)
            frozen = _launch_settings(settings, _read(folder / PROTOCOL, None))
            end += runner.rescue_timeout(frozen) - runner.WATCHDOG_SLACK_S
        end = rounds.capped(budget.get("round"), end)
        timeout = max(0.0, end - now) + runner.WATCHDOG_SLACK_S  # the slack records and designates what exists
        try:
            exits[slug]["finalize"] = _run_finalize_process(slug, run_ids[slug], root=root, python=python, data=data,
                                                            sets=sets, out=folder / FINAL / "finalize.out",
                                                            timeout=timeout)
        except Exception as error:  # noqa: BLE001
            runner._say(f"[{slug}] could not finalize: {type(error).__name__}: {error}")
            exits[slug]["finalize"] = -1
        return exits[slug]["finalize"]

    def baseline(slug) -> bool:
        """The first wave (fora.round): the problem's budget and its baseline phase; then its clock stops."""
        if not start(slug):
            return False
        folder = runs_dir / slug / run_ids[slug]
        if not rounds.baseline_over(folder, budgets[slug]):
            step((slug, combined.TEAM), "baseline")
            if not runner.interrupted() and not protocol_held.get(slug):
                rounds.pause(folder, budgets[slug])
        return True

    def improve(slug) -> None:
        """The second wave: the clock runs again, the improve phase, then finalize on the same slot."""
        if not protocol_held.get(slug):
            rounds.resume(runs_dir / slug / run_ids[slug], budgets[slug])
        step((slug, combined.TEAM), "improve")
        if not runner.interrupted():
            finish(slug)

    if by_waves:
        def covered(slug) -> bool:
            pin = pinned[slug][1] or {}
            return bool(pin.get("sha256")) and not pin.get("suspended")

        rounds.waves(rounds.coverage_order(slugs, covered), baseline, improve, concurrency=concurrency)
    else:
        runner.pipeline([(slug, name) for slug in slugs for name in names], ["baseline", "improve"], step,
                        concurrency=concurrency, group=lambda unit: unit[0], finish=finish, start=start)
    summary = summarize(runs_dir, slugs, run_ids, exits)
    if mode == "combined":
        summary["combined"] = rounds.report(settings, {slug: pinned[slug][0] for slug in slugs}, run_ids)
    path = runner.unique_path(runs_dir, f"summary-{stamp}-{mode}")
    path.write_text(json.dumps(summary, indent=2, default=str))
    runner._say(table(summary))
    runner._say(f"Summary saved to {path}")
    return summary


def summarize(runs_dir: Path, slugs: list[str], run_ids: dict, exits: dict | None = None) -> dict:
    problems = []
    for slug in slugs:
        folder = Path(runs_dir) / slug / str(run_ids.get(slug))
        data = _read(folder / FINAL / RECORD, {}) or {}
        problems.append({"slug": slug, "run_id": run_ids.get(slug), "exit": (exits or {}).get(slug, {}),
                         "pin": data.get("pin"), "shortlist": [s.get("name") for s in data.get("shortlist") or []],
                         "held": [{"name": h.get("name"), "why": h.get("why")} for h in data.get("held") or []],
                         "contenders": data.get("contenders"), "outcome": data.get("outcome"),
                         "decision": data.get("decision"), "budget": (data.get("budget") or {}).get("tracks")})
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "problems": problems,
            "released": sum(1 for p in problems if (p.get("decision") or {}).get("released"))}


def table(summary: dict) -> str:
    lines = []
    for p in summary["problems"]:
        decision = p.get("decision") or {}
        lines.append(f"{p['slug']}: shortlist {p.get('shortlist')}, held {[h['name'] for h in p.get('held') or []]}, "
                     f"contenders {p.get('contenders')}, outcome {(p.get('outcome') or {}).get('outcome')}, "
                     + (f"released {decision['released']} ({decision.get('version')})" if decision.get("released")
                        else f"nothing released: {str(decision.get('why'))[:200]}"))
    lines.append(f"{summary['released']}/{len(summary['problems'])} problems released")
    return "\n".join([*lines, *(rounds.report_lines(summary["combined"]) if "combined" in summary else [])])


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.paired", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("finalize", help="the common comparison of one paired run (after both tracks closed)")
    one.add_argument("slug")
    one.add_argument("--run-id", required=True)
    one.add_argument("--data")
    one.add_argument("--python")
    one.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    show = sub.add_parser("show", help="the paired record of one run")
    show.add_argument("slug")
    show.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    from fora import coordinator
    from fora import problem as problem_loader

    settings = config.load(overrides=coordinator.parse_sets(getattr(args, "set", [])))
    if args.command == "show":
        print(json.dumps(_read(settings.runs_dir / args.slug / args.run_id / FINAL / RECORD, {}), indent=2))
        return
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    problem = problem_loader.load(coordinator.problem_dir(data_dir, args.slug))
    python = args.python or coordinator.algorithm_python(settings.root)
    if not python:
        raise SystemExit("No algorithm environment: pass --python")
    run_dir = settings.runs_dir / problem.slug / args.run_id
    (run_dir / FINAL).mkdir(parents=True, exist_ok=True)
    log = coordinator.make_logger(problem.slug, run_dir / FINAL)
    record = finalize(problem, run_dir, python=python, sets=args.set, log=log)
    decision = record.get("decision") or {}
    log("done: " + (f"released {decision['released']} ({decision.get('candidate')})" if decision.get("released")
                    else f"nothing released: {decision.get('why')}"))


if __name__ == "__main__":
    main()
