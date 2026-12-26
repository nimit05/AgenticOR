"""The round of a combined run (docs/COMBINED.md, "Launch, final step and round scheduling"): which problem works when,
and what waiting costs its clock.

Coverage first ([combined] coverage_first): every problem's baseline phase is dispatched before any problem's improve
phase, under the one concurrency limit (waves). A problem therefore waits between its phases, while its budget
(budget.json, bound by dispatch.json) names absolute deadlines.

THE CLOCK RULE (RULE). A problem's clock stops while it waits between the waves and at no other time. Two write-once
records beside budget.json say so: pause.json when its baseline phase has ended, resume.json when its next step (the
improve phase, or finalize) starts. Both deadlines move by exactly that pause and never pass the round's end
([combined] round_ends_at). clock() is the one place that derives them; every reader uses it (the workers' deadline,
the dispatcher, finalize). So:
- a waiting problem keeps its whole improve window and gains nothing;
- an interrupt during a phase stops nothing, as in a paired run: the downtime counts, a resume gets no new clock;
- an interrupt while a problem waits costs it nothing: it is still waiting;
- a crash after the baseline phase but before pause.json only loses time: the resume runs the finished phase again (it
  ends at once) and pauses then;
- a damaged, foreign or unordered record moves no deadline, and problems() makes the run hold.
A budget without the "round" entry (every paired run) never reads a record: its deadlines are budget.json's.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

from fora import combined, registry

DISPATCH = "dispatch.json"  # fora.paired.DISPATCH: binds the pin and the budget these records belong to
PAUSE, RESUME = "pause.json", "resume.json"
VERSION = 1
BASELINE, IMPROVE = "baseline", "improve"
RULE = ("coverage first (fora.round): every problem's baseline phase is dispatched before any improve phase; the "
        "problem's clock stops from the end of its baseline phase (pause.json) to the start of its next step "
        "(resume.json), and both deadlines move by exactly that pause, never past the round's end")


# ------------------------------------------------------------------------------------------- the declaration


def declared(settings) -> dict | None:
    """budget.json "round": the rule a combined run's clock follows. None: a paired run."""
    found = combined.policy(settings)
    if not found.enabled:
        return None
    return {"coverage_first": found.coverage_first, "ends_at": float(found.round_ends_at) or None, "rule": RULE}


def by_waves(settings) -> bool:
    """Whether run_all schedules this launch in two waves (a combined run with coverage_first)."""
    return bool((declared(settings) or {}).get("coverage_first"))


def grant_s(settings, minutes: float, started: float) -> float:
    """The wall clock a problem's budget declares, in seconds: `minutes`, capped by what is left of the round."""
    rule = declared(settings) or {}
    total = 60.0 * float(minutes)
    return total if not rule.get("ends_at") else max(0.0, min(total, rule["ends_at"] - started))


def capped(rule: dict | None, at: float) -> float:
    """`at`, never past the end of the round that `rule` (declared(), budget.json "round") names: what every step that
    may outlive its problem's own deadline asks for. A paired run and a round without an end change nothing."""
    ends = (rule or {}).get("ends_at")
    return min(at, float(ends)) if ends else at


# ------------------------------------------------------------------------------------------- the clock


def _digest(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _now(binding: Path) -> dict:
    return {"version": VERSION, "at": round(time.time(), 3), "binds": _digest(binding)}


def _write_once(path: Path, record: dict) -> None:
    """Create `path` whole and read-only, or leave the one that exists: a crash or a second writer never leaves a
    partial or a replaced record."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}-{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(record, indent=2))
        tmp.chmod(0o444)
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


def _records(run_dir: Path, budget: dict) -> tuple[dict | None, dict | None, list[str]]:
    """(pause, resume, problems) of a run: only valid records are returned."""
    found, problems = {}, []
    for name, binding in ((PAUSE, DISPATCH), (RESUME, PAUSE)):
        path = run_dir / name
        if not path.exists():
            continue
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            record = None
        if not isinstance(record, dict) or record.get("version") != VERSION or not _number(record.get("at")):
            problems.append(f"{name} is malformed")
        elif record.get("binds") is None or record["binds"] != _digest(run_dir / binding):
            problems.append(f"{name} does not belong to this run's {binding}")
        else:
            found[name] = record
    pause, resume = found.get(PAUSE), found.get(RESUME)
    if pause and pause["at"] < float(budget["declared"]):
        problems.append(f"{PAUSE} is older than the budget")
        pause = None
    if resume and pause and resume["at"] < pause["at"]:
        problems.append(f"{RESUME} is older than {PAUSE}")
        pause = None
    if resume and not pause and not problems:
        problems.append(f"{RESUME} without {PAUSE}")
    return (None, None, problems) if problems else (pause, resume, [])


def _pausable(budget: dict | None) -> bool:
    return isinstance(budget, dict) and bool((budget.get("round") or {}).get("coverage_first"))


def problems(run_dir: Path, budget: dict | None) -> list[str]:
    """Why the pause records cannot be trusted (empty: they can, or the run has none): the run holds
    (fora.paired.authenticate)."""
    return _records(Path(run_dir), budget)[2] if _pausable(budget) else []


def clock(run_dir: Path, budget: dict) -> dict:
    """The problem's effective deadlines (module docstring): {"tracks_deadline", "deadline", "paused_s", "waiting"}.
    While it waits, both are what they would be if its next step started now."""
    end, tracks_end = float(budget["deadline"]), float(budget["tracks_deadline"])
    out = {"tracks_deadline": tracks_end, "deadline": end, "paused_s": 0.0, "waiting": False}
    if not _pausable(budget):
        return out
    pause, resume, _ = _records(Path(run_dir), budget)
    if pause is None:
        return out
    paused = max(0.0, (resume["at"] if resume else time.time()) - pause["at"])
    moved = end + paused
    ends_at = budget["round"].get("ends_at")
    if ends_at:
        moved = min(moved, max(end, float(ends_at)))
    return {"tracks_deadline": round(moved - (end - tracks_end), 3), "deadline": round(moved, 3),
            "paused_s": round(paused, 3), "waiting": resume is None}


def pause(run_dir: Path, budget: dict) -> None:
    """The baseline phase has ended: the problem waits for its next step, and its clock stops (once)."""
    if _pausable(budget) and not budget.get("hold"):
        run_dir = Path(run_dir)
        _write_once(run_dir / PAUSE, _now(run_dir / DISPATCH))


def resume(run_dir: Path, budget: dict) -> None:
    """The problem's next step starts: its clock runs again (once). Nothing to do for a run that is not waiting."""
    run_dir = Path(run_dir)
    if clock(run_dir, budget)["waiting"]:
        _write_once(run_dir / RESUME, _now(run_dir / PAUSE))


def baseline_over(run_dir: Path, budget: dict) -> bool:
    """Whether the problem's first wave is behind it: a resumed launch never runs that phase again."""
    return _pausable(budget) and (Path(run_dir) / PAUSE).exists()


# ------------------------------------------------------------------------------------------- the waves


def coverage_order(slugs: list[str], covered) -> list[str]:
    """The baseline wave's order: the problems without an eligible solver first, else as given."""
    return sorted(slugs, key=lambda slug: bool(covered(slug)))


def waves(slugs: list[str], baseline, improve, *, concurrency: int) -> None:
    """Run `baseline(slug)` for every problem, then `improve(slug)` (the improve phase and finalize) for each whose
    baseline returned True, with at most `concurrency` at once and no idle barrier: once every baseline is dispatched, a
    free slot takes the problem whose baseline ended first. fora.run.pipeline schedules, so an interrupt behaves as in
    every other launch."""
    from fora import run as runner

    ended: queue.Queue = queue.Queue()

    def step(unit, _phase) -> int:
        wave, slug = unit
        if wave == BASELINE:
            go_on = False
            try:
                go_on = baseline(slug)
            finally:
                ended.put(slug if go_on else None)  # always one entry: a slot of the second wave waits for it
            return 0
        while True:  # its slot was freed by a baseline or improve phase, so nothing else could use it meanwhile
            try:
                slug = ended.get(timeout=0.25)
                break
            except queue.Empty:
                if runner.interrupted():
                    raise runner.Interrupted("no improve phase starts: fora.run was interrupted") from None
        if slug is not None:
            improve(slug)
        return 0

    units = [(BASELINE, slug) for slug in slugs] + [(IMPROVE, place) for place in range(len(slugs))]
    runner.pipeline(units, ["wave"], step, concurrency=concurrency)


def estimate(count: int, *, concurrency: int, baseline_min: float, improve_min: float) -> dict:
    """The round's wall clock in minutes when every phase takes its whole time, in the order of waves():
    {"baselines_started", "baselines_ended", "round"}."""
    slots = [0.0] * max(1, concurrency)
    begun, ended = [], []
    for _ in range(count):
        at = heapq.heappop(slots)
        begun.append(at)
        ended.append(at + baseline_min)
        heapq.heappush(slots, ended[-1])
    done = list(ended)
    for ready in sorted(ended):
        done.append(max(heapq.heappop(slots), ready) + improve_min)
        heapq.heappush(slots, done[-1])
    return {"baselines_started": max(begun, default=0.0), "baselines_ended": max(ended, default=0.0),
            "round": max(done, default=0.0)}


# ------------------------------------------------------------------------------------------- the round's report


def _score(record: dict, sha: str) -> float | None:
    """The combined score Q these bytes got in a problem's final step (paired.json), None when not measured there."""
    rows = [*(record.get("head_to_head") or []), *((record.get("fallback") or {}).get("ranking") or [])]
    return next((float(r["Q"]) for r in rows if isinstance(r, dict) and r.get("sha256") == sha and _number(r.get("Q"))),
                None)


def discovery(folder: Path, final: dict) -> dict | None:
    """Credit only this team's accepted nominees on the same final measurement as the historical reference.
    The release decision, including review status, remains separate. Fallback rankings cannot establish parity."""
    try:
        state = json.loads((folder / combined.TEAM / "state.json").read_text())
        team = state.get("paired") or {}
        if team.get("independent") is not True:
            return None
        nominees = {n["sha256"] for n in team.get("nominees") or []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    usable = [r for r in final.get("head_to_head") or [] if isinstance(r, dict) and r.get("sha256")
              and not r.get("blockers") and r.get("unmeasured") == 0 and _number(r.get("Q"))]

    def best(rows):
        top = max(rows, key=lambda r: r["Q"], default=None)
        return {k: top.get(k) for k in ("name", "sha256", "Q", "V", "A")} if top else None

    fresh = best(r for r in usable if r["sha256"] in nominees)
    old = best(r for r in usable if r["sha256"] not in nominees and
               (r.get("name") == "control" or str(r.get("name")).startswith(("hist/", "arch/"))))
    delta = {k: round(fresh[k] - old[k], 6) for k in ("Q", "V", "A")
             if fresh and old and _number(fresh[k]) and _number(old[k])}
    return {"baseline": bool(state.get("baseline")), "nominees": len(nominees), "best": fresh,
            "informed": team.get("informed", False), "prior_runs": team.get("prior_runs", []),
            "reference": old, "delta": delta or None, "reconsidered": state.get("strategy_reconsidered")}


def report(settings, problems: dict, run_ids: dict[str, str]) -> dict:
    """What the round left for each problem ({slug: Problem}): "eligible", "fallback" or "unresolved" as the registry
    stands now, the review status of an eligible solver, and its score in this run's final step. The mean gives every
    problem the same weight: an unresolved one counts 0, one not measured in this run is left out and counted."""
    from fora import coordinator

    rows = []
    for slug, problem in problems.items():
        key = registry.key_of(problem, settings)
        try:
            view = registry.view(settings, key)
        except Exception as error:  # noqa: BLE001 - reported, and never counted as a solver
            rows.append({"slug": slug, "state": "unresolved", "error": f"{type(error).__name__}: {error}", "Q": 0.0})
            continue
        sha = view["incumbent"] or view["fallback"]
        state = "eligible" if view["incumbent"] else "fallback" if sha else "unresolved"
        folder = Path(settings.runs_dir) / slug / str(run_ids.get(slug))
        try:
            record = json.loads((folder / "final" / "paired.json").read_text())
        except (OSError, ValueError):
            record = {}
        rows.append({"slug": slug, "state": state, "sha256": sha, "Q": _score(record, sha) if sha else 0.0,
                     "review_status": coordinator.release_review_status(settings, key, view["incumbent"]),
                     "discovery": discovery(folder, record)})
    scored = [r["Q"] for r in rows if r["Q"] is not None]
    return {"problems": rows, "mean_Q": sum(scored) / len(scored) if scored else None, "counted": len(scored),
            "unmeasured": [r["slug"] for r in rows if r["Q"] is None],
            "note": "a local estimate on our own sealed suites, one weight per problem: not the official score"}


def report_lines(found: dict) -> list[str]:
    """report() for the launch's log."""
    lines = [f"{r['slug']}: {r['state']}" + (f", {r['review_status'] or 'review status not recorded'}"
             if r["state"] == "eligible" else "") + (f", Q {r['Q']:.4f}" if r["Q"] is not None else ", Q not measured")
             for r in found["problems"]]
    for result in found["problems"]:
        own = result.get("discovery")
        if own:
            gap = (own["delta"] or {}).get("Q")
            comparison = "no matched comparison" if gap is None else f"matched Q difference {gap:+.6f}"
            mode = "fresh build using previous findings" if own.get("informed") else "independent baseline"
            lines.append(f"{result['slug']}: {mode} {'yes' if own['baseline'] else 'no'}, "
                         f"{own['nominees']} nominee(s), {comparison}")
    mean = "none" if found["mean_Q"] is None else f"{found['mean_Q']:.4f}"
    return [*lines, f"equal-problem mean Q {mean} over {found['counted']} problem(s), not measured in this run: "
                    f"{len(found['unmeasured'])} ({found['note']})"]


# ------------------------------------------------------------------------------------------- host load


def host_load(settings) -> dict:
    """Solver runs at once (each: 2 threads, at most fora.engine.MEMORY_MB, watched by fora.memwatch) that one team
    process and one paired problem's two track processes can start. A track prepares (one A5 session: [run] workers
    runs), then runs A3 and A4 side by side (each [budget] evolve_parallel evaluations of [run] workers runs). The team
    runs that search once, with at most both verifier sessions beside it."""
    session = max(1, int(settings.run.get("workers", 2)))
    search = 2 * max(1, int(settings.budget.get("evolve_parallel", 2))) * session
    return {"team": {"search": search, "verifiers": 2 * session, "peak": search + 2 * session},
            "two_tracks": {"preparation": 2 * session, "peak": 2 * search}}
