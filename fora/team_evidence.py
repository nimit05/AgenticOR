"""The evidence of a combined run's one development line: two verifiers, shared cases and the required list
(docs/COMBINED.md, "Verifiers, cases and the required list"). Generic: nothing here names a problem.

A5. prepare() runs one A5 session per model side in <run>/verify-<side>/, each a coordinator._Run of its own folder with
its own Context (call record, a5_private/, no research memory). A session reads the specification and nothing else:
neither the other session nor any candidate exists for it. Its "a5" is that side's pinned model, its "audit" the
opposite one. Only afterwards does the coordinator (no model) merge what may be shared into the team's kit.

Who judges an answer or a witness: the published checker, else both verifiers through the one rule of fora.recompute
(Context.kit_runs = combined.kit_folders(run_dir)). holds() says when a verifier defect leaves too few to decide
anything: A5's defect, never a solver's failure.

Private: the verifiers' code, the private stress inputs, the sealed suites and the merged kit stay in the verifier
folders and in <run>/evaluator/ (Context.evaluator). The team folder gets the tiny cases and disclosed regressions only.

A6. training_cases() and probe(): both models' generators on one coverage plan (coverage_plan). The second generator
is told which features the first left uncovered, never the first's code or instances.

Required is the versioned list every candidate and the control must pass. A case enters it only with a witness verified
against the active specification; a pass counts per input, so a new input makes every earlier pass incomplete.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from fora import (combined, config, coordinator, coverage, engine, feasibility, instances, llm, recompute, registry,
                  suites, tasks, tracks)
from fora.agents import a5_audit
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (CHECKER_ERROR, INFEASIBLE, OK, PASS, REGRESSION, STRESS, TIMEOUT, TRAIN, Budget, BudgetExceeded,
                        Candidate, Case, Context, Kit, Problem, Report, better, digest)

EVALUATOR = "evaluator"  # <run>/evaluator/a5_private/: the team's private kit and its reviews' private evidence
SELF_TEST = "a5_private/self-test.json"  # in a verifier folder
MERGE = "a5_private/merge.json"  # in the evaluator folder: how the two kits were merged
TRIES = 2  # attempts at a verifier, an audit, a suite draw or a measurement: a bounded retry, then a hold
SESSION_SHARE = 3  # a session may use at most 1/SESSION_SHARE of the team's A5 calls: the rest is for its reviews
A6_SEED = {side: 5_000_000 * k for k, side in enumerate(config.SIDES)}  # disjoint seeds inside each of A6's blocks
LATE = 2  # so many timeouts of one batch are measured once more
MIN_PROBE_S = 60.0  # a shorter adversarial loop measures nothing


# ------------------------------------------------------------------------------------------------ contexts


def private_context(ctx: Context) -> Context:
    """The team's Context: private evaluator storage outside the team folder, and both verifiers as its judges.
    fora.team builds its _Run on it."""
    root = Path(ctx.run_dir).parent
    return replace(ctx, evaluator=root / EVALUATOR, kit_runs=combined.kit_folders(root))


class Share(Budget):
    """A part of the team's budget: a limit of its own per role, every call also charged to the one shared pool."""

    def __init__(self, parent: Budget, calls: dict[str, int]):
        super().__init__(calls, parent.deadline)
        self.parent = parent

    def charge(self, role: str) -> None:
        super().charge(role)
        self.parent.charge(role)

    def add(self, role: str, n: int) -> None:
        super().add(role, n)
        self.parent.add(role, n)

    def left(self, role: str) -> int:
        return min(super().left(role), self.parent.left(role))

    def remaining_s(self) -> float:
        return min(super().remaining_s(), self.parent.remaining_s())


@dataclass
class SessionContext(Context):
    """The Context of an A5 session and of A6, whose calls are no task's: each names its id in the call record, so that
    a restart can count it (fora.tasks.Cast.resume). `silent` is not empty while the provider answers nothing: a session
    reads an outage as a missing kit or audit, which would pass for a verifier defect."""

    silent: list[str] = field(default_factory=list)

    def ask(self, role: str, messages: list[dict], **kw) -> str:
        try:
            reply = super().ask(role, messages, tags={"call": uuid.uuid4().hex}, **kw)
        except llm.LLMError as error:
            if error.outage:
                self.silent.append(role)
            raise
        self.silent.clear()
        return reply


def _part(budget: Budget, role: str, parts: int) -> dict[str, int]:
    total = budget.calls.get(role)
    return {} if total is None else {role: -(-total // parts)}


def _run_root(run) -> Path:
    return Path(run.ctx.run_dir).parent


def _session(run, side: str) -> coordinator._Run:
    """One side's A5 session: a coordinator of <run>/verify-<side>/ that knows the roles "a5" and "audit" only."""
    pair = config.paired_pair(run.ctx.settings.paired)
    folder = _run_root(run) / combined.VERIFIERS[side]
    folder.mkdir(parents=True, exist_ok=True)
    settings = copy.deepcopy(run.ctx.settings)
    settings.models_by_role = {"a5": [pair[side]], "audit": [pair[combined.opposite(side)]]}
    settings.extra["track"] = folder.name  # the suites' track in the store (fora.paired.kit_sources)

    def log(message: str) -> None:  # its own file: a session's log may name private cases
        with (folder / "log.txt").open("a") as file:
            file.write(f"{time.strftime('%H:%M:%S')} {message}\n")

    calls = _part(run.ctx.budget, "a5", SESSION_SHARE) | _part(run.ctx.budget, "audit", len(config.SIDES))
    ctx = SessionContext(run_dir=folder, settings=settings, python=run.ctx.python, budget=Share(run.ctx.budget, calls),
                  memory=None, log=log, workers=max(1, run.ctx.workers // len(config.SIDES)))
    session = coordinator._Run(run.p, ctx)
    used, made = session.st.get("calls_used") or {}, tasks.calls_made(folder)
    ctx.budget.used = {role: max(int(used.get(role, 0)), len(made.get(role, ()))) for role in {*used, *made}}
    return session


# --------------------------------------------------------------------------------------- the state of the tests


def _read(path: Path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def defects(run_dir: Path) -> dict[str, str]:
    """{side: why its verifier may not be relied on, "" when it may}. A missing kit, audit or self-test, or a
    self-test of other code, is a defect: nothing is approved by absence."""
    out = {}
    for side, name in combined.VERIFIERS.items():
        folder = Path(run_dir) / name
        kit = a5.load_kit(folder)
        if kit is None or not kit.verifier.strip():
            out[side] = "its A5 session gave no verifier"
            continue
        found = []
        copy_path = folder / coordinator.KIT
        if copy_path.exists() and _read(copy_path) != kit.to_dict():
            found.append("the coordinator's kit differs from A5's kit")
        state = _mapping(_read(folder / coordinator.STATE))
        audit = _mapping(_mapping(state.get("paired")).get("audit"))
        if audit.get("decision") != PASS:
            found.append("the opposite family's audit " + (
                f"confirmed {audit.get('confirmed')} defect(s) that still reproduce" if audit.get("confirmed")
                else f"is missing ({audit.get('decision') or 'not run'})"))
        tests = _mapping(_read(folder / SELF_TEST))
        if tests.get("verifier") != recompute.Verifier(folder, kit).digest:
            found.append("its present code was not self-tested")
        failed = tests.get("failed")
        if isinstance(failed, list) and all(isinstance(reason, str) and reason.strip() for reason in failed):
            found.extend(failed)
        else:
            found.append("its self-test result is missing or damaged")
        out[side] = "; ".join(found)
    return out


def holds(run_dir: Path, problem: Problem) -> list[str]:
    """Why no decision that rests on the verifiers may be taken now ([]: none). Both must be sound when they alone
    judge; beside a published checker one sound verifier is enough. A5's defects, never a solver's. A damaged required
    list holds everything too: nobody can say what a solver must pass."""
    lost = [] if required_kit(run_dir) else [f"the shared required list of {combined.TEAM} is damaged"]
    found = {side: why for side, why in defects(run_dir).items() if why}
    if not found or (problem.checker and len(found) < len(config.SIDES)):
        return lost
    return lost + [f"verifier defect ({combined.VERIFIERS[side]}): {why}" for side, why in found.items()]


def shortlist_holds(run_dir: Path, problem: Problem, track: dict) -> list[str]:
    """The pilot and final comparison require the evidence on which the team closed its shortlist."""
    missing = holds(run_dir, problem)
    if not missing and track.get("closed"):
        if track.get("required_digest") != Required(Path(run_dir) / combined.TEAM).digest:
            missing.append(f"the shared required list of {combined.TEAM} is not the one its shortlist closed on")
    return missing


def _self_test(session, other: Path) -> None:
    """Test the session's verifier: on its own enumerated tiny cases (recompute.examine: the known optimum, a wrong
    reported objective, malformed decisions) and on the other kit's (recompute.diagnose). Where the verifiers alone
    judge, one without a settled case of its own is examined on the other kit's, and one no case tested is a defect.
    Only the pinned model may have written it. Written to SELF_TEST, bound to its code and its own cases."""
    folder = session.ctx.run_dir
    verifier, against = (recompute.Verifier(run, a5.load_kit(run)) for run in (folder, other))
    python, failed = session.ctx.python, []
    if verifier.kit.verifier.strip():
        tested = verifier
        if not session.p.checker and not recompute.examples(verifier.kit):
            tested = replace(verifier, kit=replace(verifier.kit, tiny=against.kit.tiny))
            if not recompute.examples(tested.kit):
                failed.append("no settled tiny case of either kit tested it")
        failed += [why for why in (recompute.examine(python, tested),
                                   recompute.diagnose(python, verifier, [against])) if why]
    answered = tracks.models_used(folder, ["a5"])
    audit = (session.st.get("paired") or {}).get("audit") or {}
    for role, models in (("a5", answered), ("audit", audit.get("auditor") or [])):
        pinned = session._models(role)[0]
        foreign = [m for m in models if not coordinator._alias(m, pinned)]
        if foreign:
            failed.append(f"unexpected model(s) {foreign} answered its {role} calls for {pinned}")
        elif not models and (role == "a5" or audit.get("decision") == PASS):
            failed.append(f"no recorded {role} answer by {pinned}")
    session.ctx.save(SELF_TEST, {"verifier": verifier.digest, "failed": failed, "models": answered,
                                 "cases": {run.run.name: [c.name for c in recompute.examples(run.kit)]
                                           for run in (verifier, against)}, "time": round(time.time(), 3)})


def _verdict(run, instance: str, solution: str) -> dict:
    """{"ok": True | False | None, "objective", "why"} of the run's judge on one solution, its reported value included.
    None is no verdict (a crash, a disagreement, a missing verifier; tried TRIES times): never a rejection."""
    answer = _read(solution)
    claimed = answer.get("objective_value") if isinstance(answer, dict) else None
    for _ in range(TRIES):
        found = engine.judge(run.ctx.python, run.checker, instance, Path(solution), claimed)
        if found["status"] != CHECKER_ERROR:
            break
    return {"ok": {OK: True, INFEASIBLE: False}.get(found["status"]), "objective": found["objective"],
            "why": found["message"][:300]}


# -------------------------------------------------------------------------------------- the two A5 sessions


def _prepared(session) -> Kit:
    """The session's kit from the specification alone; again (TRIES in all) while it has no verifier."""
    kit = Kit(invariants=[], verifier="", tiny=[], stress=[])
    for _ in range(TRIES):
        try:
            kit = a5.prepare(session.p, session.ctx)
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001 - a session without a kit is a verifier defect: holds() reports it
            kit = replace(kit, notes=f"A5 prepare failed: {type(error).__name__}: {error}")
        if kit.verifier.strip():
            break
    return kit


def _frozen(session, kind: str) -> list[dict]:
    """The session's suites of `kind` that were frozen (a rejected draw does not count)."""
    return [s for s in session.suite_store.suites(run=session.run_key, kind=kind)
            if s["status"] in ("frozen", "retired")]


def _set_kit(session, kit: Kit) -> None:
    """Both records of a session's kit: the coordinator's (the final step reads it) and A5's (fora.recompute does)."""
    session.set_kit(kit)
    a5._save_kit(session.ctx, kit)


def _hold_session(session) -> dict[str, tuple[list[Case], dict]]:
    """One side's whole session: its kit, its two suites' cases (drawn, not yet frozen) and the audit of its tests by
    the opposite family with the one correction (_Run.test_audit). Nothing already done is done again on a resume."""
    has_kit = session.kit is not None and bool(session.kit.verifier.strip())
    with ThreadPoolExecutor(max_workers=1 + len(suites.SCORED_KINDS)) as pool:
        kit = None if has_kit else pool.submit(_prepared, session)

        def verifier() -> str:  # its own verifier checks its witnesses here; both do before a suite is frozen
            return kit.result().verifier if kit is not None else session.kit.verifier

        draws = {kind: pool.submit(session.suite_job, kind, verifier) for kind in suites.SCORED_KINDS
                 if not _frozen(session, kind)}
        drawn = {kind: job.result() for kind, job in draws.items()}
        if kit is not None:
            session.set_kit(kit.result())
    if not session.p.checker and session.kit.verifier.strip() and not recompute.examples(session.kit):
        try:  # once per preparation, within the session's share of calls: no settled case could test the verifier
            _set_kit(session, a5.redraw_tiny(session.p, session.kit, session.ctx))
        except Exception as error:  # noqa: BLE001 - BudgetExceeded too: the kit stands, holds() reports what it lacks
            session.event("A5", "no new tiny cases", why=f"{type(error).__name__}: {str(error)[:300]}")
    record = session.st.setdefault("paired", {})
    for _ in range(TRIES):
        if (record.get("audit") or {}).get("decision") == a5_audit.UNAVAILABLE:
            del record["audit"]  # nobody answered: asked again, then held
        session.test_audit()
        if (record.get("audit") or {}).get("decision") != a5_audit.UNAVAILABLE:
            break
    session.save()
    _set_kit(session, session.kit)  # with the audit's corrections
    return drawn


def _freeze(run, session, drawn: dict) -> dict[str, str | None]:
    """Freeze the session's two suites before any search: {kind: suite id, None when no case survived}."""
    out = {}
    for kind in suites.SCORED_KINDS:
        found = _frozen(session, kind)
        for attempt in range(TRIES if not found else 0):
            cases, info = drawn.get(kind, ([], {})) if attempt == 0 else session.suite_job(kind)
            cases = [c for c in _rejudged(run, cases) if feasibility.known_feasible(c)]
            session.freeze_suite(kind, cases, info, purpose="frozen before search")
            found = _frozen(session, kind)
            if found:
                break
        out[kind] = found[-1]["id"] if found else None
    return out


def _rejudged(run, cases: list[Case]) -> list[Case]:
    """Cases drawn in one session, judged by its own verifier only when no checker is published: then their witnesses
    need both verifiers, and without them a case's feasibility is unknown."""
    if run.p.checker:
        return cases
    out = []
    for case in cases:
        expected = dict(case.expected or {})
        verdict = _verdict(run, case.path, expected["witness"]) if expected.get("witness") else {"ok": None}
        out.append(replace(case, expected=expected | {"witness_objective": verdict["objective"]}
                           if verdict["ok"] is True else None))
    return out


def prepare(run) -> Kit:
    """Both isolated A5 sessions, then the merged development kit, before any candidate exists. `run` is the team's
    coordinator, on a private_context. Returns the kit, also set on `run` (with the registry's regressions merged:
    _Run.merge_regressions). Safe to call at every phase start: a finished preparation is only read; one with holds is
    tried again, keeping what the team disclosed meanwhile. The sealed suites are frozen last, so every shared input is
    already on the exposure record when their overlap is checked (suites.Store.freeze)."""
    if run.ctx.evaluator is None or tuple(run.ctx.kit_runs) != combined.kit_folders(_run_root(run)):
        raise ValueError("the team's Context must be a private_context()")
    root = _run_root(run)
    if run.kit is not None and _read(run.ctx.evaluator / MERGE) and not holds(root, run.p):
        run.merge_regressions()
        return run.kit
    sessions = {side: _session(run, side) for side in config.SIDES}
    with ThreadPoolExecutor(max_workers=len(sessions)) as pool:
        jobs = {side: pool.submit(_hold_session, s) for side, s in sessions.items()}
        drawn = {side: job.result() for side, job in jobs.items()}
    record: dict = {"resolved": [], "excluded": []}
    tiny = _merged_tiny(run, sessions, record)
    for side, session in sessions.items():
        _self_test(session, sessions[combined.opposite(side)].ctx.run_dir)
    found = defects(root)
    kit = _merged_kit(run, sessions, tiny, found)
    register(run, [*kit.tiny, *kit.stress, *kit.regression])
    run.set_kit(kit)
    run.merge_regressions()
    record |= {"suites": {side: _freeze(run, s, drawn[side]) for side, s in sessions.items()},
               "defects": {side: why for side, why in found.items() if why}, "holds": holds(root, run.p),
               "out": [side for side, s in sessions.items() if s.ctx.silent]}
    run.ctx.save(str(run.ctx.evaluator / MERGE), record)
    run.st["verifiers"] = record
    run.event("A5", "two verifiers prepared", why=f"{len(kit.tiny)} tiny, {len(kit.stress)} private stress case(s); "
              f"{len(record['excluded'])} conflicting tiny case(s) excluded; "
              f"verifier defects: {record['defects'] or 'none'}"
              + ("; HOLD" if record["holds"] else ""))
    return run.kit


# ------------------------------------------------------------------------------------------ the shared kit


def _content(case: Case) -> str | None:
    found = suites.hashes(case.path)
    return found[0] if found else None


def _unique(cases: list[Case], seen: set[str]) -> list[Case]:
    """The cases whose canonical content is not in `seen` (extended): the first of each kept, unreadable dropped."""
    out = []
    for case in cases:
        content = _content(case)
        if content is not None and content not in seen:
            seen.add(content)
            out.append(case)
    return out


def _enumerated(session, case: Case) -> dict | None:
    """The session's own exact enumeration of another kit's tiny case, checked as its own are; None: no result."""
    module = session.ctx.run_dir / "a5_private" / "tiny.py"
    if not module.is_file():
        return None
    out = session.ctx.run_dir / "a5_private" / "cross" / f"{digest(case.path)}.solution.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    brute = a5._brute(session.ctx, module, case.path, out)
    if brute.get("error"):
        return None
    return a5._expect_one(session.p, session.ctx, session.kit.verifier, case.name, case.path, brute)[0]


def _claim(expected: dict) -> dict:
    return {k: expected.get(k) for k in ("feasible", "objective")}


def _conflict(a: dict, b: dict) -> bool:
    """Two expectations of one instance contradict each other (an unknown one contradicts nothing)."""
    if a.get("feasible") is None or b.get("feasible") is None:
        return False
    values = (a.get("objective"), b.get("objective"))
    return a["feasible"] != b["feasible"] or (None not in values and not a5._close(*values))


def _settled(run, path: str, opinions: list[dict]) -> tuple[dict | None, bool]:
    """(the expectation two enumerations of one instance support, whether they conflicted); None: unresolved. A conflict
    is decided by the solutions: the best one the judge accepts refutes an enumeration that missed it, and a claim
    whose solution is rejected supports nothing."""
    if len(opinions) == 1 or not _conflict(*opinions):
        return max(opinions, key=lambda e: (e.get("feasible") is not None, e.get("objective") is not None)), False
    winner, value = None, None
    for opinion in opinions:
        verdict = _verdict(run, path, opinion["solution"]) if opinion.get("solution") else {"ok": None}
        if verdict["ok"] is True and (winner is None or better(verdict["objective"], value, run.p.direction)):
            winner, value = opinion, verdict["objective"]
    if winner is None:
        return None, True
    exact = winner.get("objective") is not None and a5._close(winner["objective"], value)
    return winner | {"feasible": True, "objective": value if exact else None}, True


def _merged_tiny(run, sessions: dict, record: dict) -> list[Case]:
    """Both kits' tiny cases, one per canonical content, each enumerated by both sessions. A conflict the judge cannot
    settle excludes the case; a side whose expectation was refuted loses the case from its own kit too (the final step
    reads the side kits). Copied into the team folder, with their solutions: tiny cases are shareable."""
    groups: dict[str, dict[str, Case]] = {}
    for side, session in sessions.items():
        for case in session.kit.tiny:
            groups.setdefault(_content(case) or case.path, {}).setdefault(side, case)
    out, refuted = [], {side: set() for side in sessions}
    for own in groups.values():
        first, case = next(iter(own.items()))
        opinions = {side: own[side].expected if side in own else _enumerated(s, case) for side, s in sessions.items()}
        opinions = {side: e for side, e in opinions.items() if e}
        expected, conflict = _settled(run, case.path, list(opinions.values()))
        name = f"{first}-{case.name}"
        if conflict:
            record["resolved" if expected else "excluded"].append(
                {"case": name, "claims": {s: _claim(e) for s, e in opinions.items()},
                 "kept": _claim(expected) if expected else None})
        for side, mine in own.items():
            if expected is None or _conflict(mine.expected, expected):
                refuted[side].add(mine.name)
        if expected is not None:
            out.append(_shared_tiny(run, case, name, expected))
    for side, names in refuted.items():
        if names:
            kit = sessions[side].kit
            _set_kit(sessions[side], replace(kit, tiny=[c for c in kit.tiny if c.name not in names]))
    return out


def _shared_tiny(run, case: Case, name: str, expected: dict) -> Case:
    folder = run.ctx.run_dir / "cases" / "tiny"
    folder.mkdir(parents=True, exist_ok=True)
    path, solution = folder / f"{name}.json", folder / f"{name}.solution.json"
    path.write_bytes(Path(case.path).read_bytes())
    shared = {k: v for k, v in expected.items() if k not in ("checks", "solution")}
    if expected.get("solution"):
        solution.write_bytes(Path(expected["solution"]).read_bytes())
        shared["solution"] = str(solution)
    return replace(case, name=name, path=str(path), expected=shared)


def _merged_kit(run, sessions: dict, tiny: list[Case], found: dict[str, str]) -> Kit:
    """The team's kit: the shared tiny cases, then every private stress and regression case of both sides, one per
    canonical content. What the team already holds (disclosures, replaced stress cases) comes first and is kept. Its
    verifier, a reviewer's second opinion beside the judge, is the first one without a known defect."""
    before = run.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
    kits = {side: s.kit for side, s in sessions.items()}
    seen = {c for c in map(_content, run.p.public) if c}
    tiny = _unique(tiny, seen)
    regression = _unique([*before.regression, *(replace(c, name=f"{side}-{c.name}") for side, k in kits.items()
                                                for c in k.regression)], seen)
    stress = _unique([*before.stress, *(replace(c, name=f"{side}-{c.name}") for side, k in kits.items()
                                        for c in k.stress)], seen)
    invariants = {f"{side}:{' '.join(i.split())}": None for side, k in kits.items() for i in k.invariants}
    return Kit(invariants=list(invariants), verifier=next((k.verifier for s, k in kits.items() if not found[s]), ""),
               tiny=tiny, stress=_rejudged(run, stress), regression=regression,
               generator=next((k.generator for k in kits.values() if k.generator), ""), notes=before.notes)


def register(run, cases: list[Case], *, generator: str | None = None) -> None:
    """Put development inputs (and the generator that made them) on the exposure record (suites.Store.register), so none
    is ever drawn as a validation or final case. Raises when one cannot be recorded: such a case must not be used."""
    count = run.suite_store.register(cases, run=run.run_key, track=run.track, generator=generator)
    if count != len(cases):
        raise ValueError(f"{len(cases) - count} development input(s) cannot be read, so not recorded as exposed")


# ------------------------------------------------------------------------------------------- required list


class Damaged(RuntimeError):
    """The required list, or a file it requires, is unreadable or changed: hold, never read it as fewer cases."""


def _fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Required:
    """<team>/required.json: the versioned list of known-feasible cases every candidate and the control must pass.

    One entry per canonical input, whatever names it came under; a new input or a stricter time limit advances
    `version`. Results are kept per solver SHA-256 and input: a pass answers for exactly the input and limit it ran, and
    a confirmed feasibility failure of the same bytes stays (another run that passes does not erase it). Every operation
    reads the file under a lock and writes it atomically, so threads, processes and a resume share it."""

    def __init__(self, team_dir: Path):
        self.path = Path(team_dir) / "required.json"
        self.marker = self.path.with_suffix(".lock")  # not empty once the list was written: a lost list is noticed

    @contextlib.contextmanager
    def _open(self, *, write: bool = False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.marker.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            data = self._load()
            yield data
            if write:
                scratch = self.path.with_suffix(f".{os.getpid()}.tmp")
                scratch.write_text(json.dumps(data | {"seal": _fingerprint(data)}, indent=1))
                os.replace(scratch, self.path)
                if not self.marker.stat().st_size:
                    lock.write("written\n")
                    lock.flush()  # before the lock is released

    def _load(self) -> dict:
        if not self.path.is_file():
            if self.marker.stat().st_size:
                raise Damaged(f"{self.path} is gone")
            return {"version": 0, "key": None, "entries": [], "passed": {}, "failed": {}, "log": []}
        data = _read(self.path)
        if not isinstance(data, dict) or data.pop("seal", None) != _fingerprint(data):
            raise Damaged(f"{self.path} is unreadable or does not match its seal")
        return data

    @staticmethod
    def _case(entry: dict) -> Case:
        case = Case.from_dict(entry["case"])
        if _content(case) != entry["content"] or suites.hashes(case.expected["witness"]) != tuple(entry["witness"]):
            raise Damaged(f"required case {case.name}: its input or witness is gone or changed")
        return case

    @property
    def version(self) -> int:
        with self._open() as data:
            return data["version"]

    @property
    def cases(self) -> tuple[Case, ...]:
        with self._open() as data:
            return tuple(self._case(e) for e in data["entries"])

    @property
    def digest(self) -> str:
        """What the list requires: every input with its limit, and the specification and checker it was verified by."""
        with self._open() as data:
            return _fingerprint([data["key"], sorted([e["content"], e["case"]["time_limit"]] for e in data["entries"])])

    def add(self, cases: list[Case], why: str) -> int:
        """Require `cases`, each verified first (verified()). Returns the version, advanced when anything new is
        required. Refuses (ValueError) an unverified, scored or private case and one of another specification."""
        with self._open(write=True) as data:
            changed = []
            for case in cases:
                proof = (case.expected or {}).get("verified") or {}
                if case.kind in suites.SCORED_KINDS or "a5_private" in Path(case.path).parts:
                    raise ValueError(f"{case.name} is private or scored: disclose it first")
                if not proof or proof["content"] != _content(case):
                    raise ValueError(f"{case.name} has no verified witness: it cannot block")
                data["key"] = data["key"] or proof["key"]
                if data["key"] != proof["key"]:
                    raise ValueError(f"{case.name} was verified against another specification or checker")
                entry = next((e for e in data["entries"] if e["content"] == proof["content"]), None)
                if entry is None:
                    ids = {e["case"]["name"] for e in data["entries"]}
                    name = case.name if case.name not in ids else f"{case.name}~{proof['content'][:12]}"
                    data["entries"].append({
                        "content": proof["content"], "witness": list(suites.hashes(case.expected["witness"])),
                        "names": [case.name], "added": data["version"] + 1, "why": why[:300],
                        "case": replace(case, name=name, kind=REGRESSION).to_dict()})
                    changed.append(name)
                    continue
                if case.name not in entry["names"]:
                    entry["names"].append(case.name)
                if case.time_limit < entry["case"]["time_limit"]:  # a pass under the looser limit shows nothing
                    entry["case"]["time_limit"] = case.time_limit
                    for passed in data["passed"].values():
                        passed.pop(entry["content"], None)
                    changed.append(entry["case"]["name"])
            if changed:
                data["version"] += 1
                data["log"].append({"version": data["version"], "cases": changed, "why": why[:300],
                                    "time": round(time.time(), 3)})
            return data["version"]

    def missing(self, sha: str) -> tuple[Case, ...]:
        """The required cases solver `sha` has not passed (not measured yet, or failed)."""
        with self._open() as data:
            done = data["passed"].get(sha) or {}
            return tuple(self._case(e) for e in data["entries"] if e["content"] not in done)

    def failed(self, sha: str) -> dict[str, str]:
        """{required case: failure class} of the solver's confirmed feasibility failures."""
        with self._open() as data:
            found = data["failed"].get(sha) or {}
            return {e["case"]["name"]: found[e["content"]] for e in data["entries"] if e["content"] in found}

    def complete(self, sha: str) -> bool:
        """The solver passed every case of the PRESENT version."""
        return not self.missing(sha)

    def passed(self, sha: str, report: Report, cases: list[Case] = ()) -> bool:
        """Record what `report` shows of solver `sha` and return complete(sha). `cases`: the cases that ran, matching
        rows to inputs by content (else by the names an input is known under, when only one input has the name). A row
        no judge measured (a checker error, a host sleep, verifiers that disagree) is neither a pass nor a failure; a
        pass under a longer limit and a failure under a shorter one show nothing."""
        ran = {}
        for case in cases:
            ran.setdefault(case.name, set()).add(_content(case))
        with self._open(write=True) as data:
            passes, failures = data["passed"].setdefault(sha, {}), data["failed"].setdefault(sha, {})
            for row in report.results:
                hits = [e for e in data["entries"] if ({e["content"]} == ran.get(row.case) if cases
                                                       else row.case in {*e["names"], e["case"]["name"]})]
                if len(hits) != 1 or not row.measured:
                    continue
                if row.status in (OK, INFEASIBLE):
                    if data["key"]["checker"] == "none":
                        if row.verifier_count < recompute.PAIR:
                            continue
                    elif not row.checked:
                        continue
                entry, limit = hits[0], hits[0]["case"]["time_limit"]
                klass = feasibility.classify(row, self._case(entry), direction=data["key"]["direction"])["class"]
                if klass in feasibility.FEASIBILITY:
                    if row.limit >= limit:
                        failures[entry["content"]] = klass
                        passes.pop(entry["content"], None)
                elif row.ok and row.limit <= limit and entry["content"] not in failures:
                    passes[entry["content"]] = data["version"]
        return self.complete(sha)

    def kit(self) -> Kit:
        """The list as a kit's regression cases, for fora.required.build beside the verifier folders' kits."""
        return Kit(invariants=[], verifier="", tiny=[], stress=[], regression=list(self.cases))


def required_kit(run_dir: Path) -> Kit | None:
    """The team's required list as a kit, for the final step of the run in `run_dir`; None when damaged (holds())."""
    try:
        return Required(Path(run_dir) / combined.TEAM).kit()
    except (Damaged, OSError, KeyError, TypeError, ValueError):
        return None


# ------------------------------------------------------------------------- what may enter the required list


def verified(run, case: Case) -> tuple[Case | None, str]:
    """(`case` with proof that its witness solves it under the active specification, "") or (None, why not)."""
    witness = (case.expected or {}).get("witness")
    content = _content(case)
    if content is None or not witness or suites.hashes(witness) is None:
        return None, "its input or its feasible witness cannot be read"
    verdict = _verdict(run, case.path, witness)
    if verdict["ok"] is not True:
        found = "its witness was rejected" if verdict["ok"] is False else "no verdict on its witness"
        return None, f"{found}: {verdict['why']}"
    key = {"spec": registry.spec_digest(run.p), "checker": registry.checker_digest(run.p), "direction": run.p.direction}
    return replace(case, expected=dict(case.expected) | {
        "feasible": True, "blocking": True, "witness_objective": verdict["objective"],
        "verified": {"by": verdict["why"], "content": content, "key": key}}), ""


def block(run, required: Required, cases: list[Case], why: str) -> dict:
    """Require every case whose witness is verified, and give it to the kit so that C1 and C2 run it. Returns
    {"version", "added": [names], "held": [{"case", "why"}], "advisory": [names]}: a held case blocks nobody, and an
    advisory one (fora.feasibility) only joins the kit, where C2 runs it and the authors see it."""
    ready, held, advice = [], [], []
    if combined.advisory(run.ctx.settings):
        cases = feasibility.advise(cases)
    for case in cases:
        found, problem = verified(run, case)
        if found is None:
            held.append({"case": case.name, "why": problem})
        else:
            (advice if feasibility.advisory(found) else ready).append(found)
    before = required.version
    if ready or advice:
        register(run, [*ready, *advice])
    if ready:
        required.add(ready, why)
    present = {_content(c) for c in run.kit.regression}
    fresh = [c for c in (*required.cases, *advice) if _content(c) not in present]
    if fresh:
        run.set_kit(replace(run.kit, regression=[*run.kit.regression, *fresh]))
    version = required.version
    if version != before or held:
        run.event("required", "list advanced" if version != before else "cases held", why=f"version {version}, "
                  f"{len(required.cases)} case(s): {why}" + (f"; held {held[:3]}" if held else ""))
    return {"version": version, "added": [c.name for c in ready], "held": held, "advisory": [c.name for c in advice]}


def reconcile(run, required: Required) -> dict:
    """Bring in what is known elsewhere: the kit's regression cases and the registry's suite, as the one release list
    resolves them (fora.required.build), by content. Adds "problems": registry evidence that is unavailable (hold)."""
    cases, record = coordinator.required_regressions(run.p, run.ctx.settings, [("kit", run.kit)],
                                                     reserved={c.name for c in run.p.public})
    known = {_content(c): c.time_limit for c in required.cases}
    new = [c for c in cases if feasibility.blocks(c)
           and known.get(_content(c), c.time_limit + 1) > c.time_limit]
    return block(run, required, new, "known regression cases") | {"problems": record["problems"]}


def triage(run, cases: list[Case], report: Report) -> dict[str, list[Case]]:
    """What each of a solver's rows on known-feasible cases asks for: "block" (a feasibility failure: block()),
    "disclose" (one on a private case: a5.disclose before it may block), "training" (a quality gap: evidence for the
    searches, never a blocker), "unmeasured" (a checker crash or missing measurement: measure again, else hold)."""
    out = {"block": [], "disclose": [], "training": [], "unmeasured": []}
    rows = {r.case: r for r in report.results}
    for case in cases:
        row = rows.get(case.name)
        if row is None or not row.measured:
            out["unmeasured"].append(case)
        elif feasibility.known_feasible(case):
            klass = feasibility.classify(row, case, direction=run.p.direction)["class"]
            if klass in feasibility.FEASIBILITY:
                out["training" if feasibility.advisory(case) else "disclose" if case.kind == STRESS else "block"].append(case)
            elif klass == feasibility.GAP:
                out["training"].append(case)
    return out


def measured(run, cand: Candidate, cases: list[Case], label: str) -> Report:
    """`cand` on `cases` with stored results reused (fora.evidence) and unmeasured rows run again, TRIES in all. So is a
    timeout on at most LATE cases, which can be the machine's load: the second run decides. More of them are the
    solver's."""
    rows, todo = {}, list(cases)
    for attempt in range(TRIES):
        if todo:
            found = run.evaluate(cand, todo, label + (f"-retry{attempt}" if attempt else ""), reuse=True)
            rows |= {r.case: r for r in found.results}
            late = {c.name for c in todo if c.name in rows and rows[c.name].status == TIMEOUT}
            todo = [c for c in todo if c.name not in rows or not rows[c.name].measured
                    or (c.name in late and len(late) <= LATE)]
    return Report([rows[c.name] for c in cases if c.name in rows])


def recheck(run, required: Required, solvers: dict[str, Candidate]) -> dict[str, dict]:
    """Every affected candidate AND the control on the required cases it has not passed. Returns {label: {"sha256",
    "version", "complete", "failed", "unmeasured"}}. Only "failed" is the solver's; an incomplete solver without it
    waits for a measurement."""
    out = {}
    for label, cand in solvers.items():
        sha = run.exact_sha(cand)
        failed = required.failed(sha)
        todo = [c for c in required.missing(sha) if c.name not in failed]
        if todo and not run.out_of_time():
            required.passed(sha, measured(run, cand, todo, f"required-v{required.version}"), todo)
        failed = required.failed(sha)
        waiting = [c.name for c in required.missing(sha) if c.name not in failed]
        out[label] = {"sha256": sha, "version": required.version, "complete": not failed and not waiting,
                      "failed": failed, "unmeasured": waiting}
    return out


# -------------------------------------------------------------------- A6: two generators on one coverage plan

PLAN = "cases/coverage-plan.json"
AXES = ("size", "density", "tightness")
LOW, HIGH = 0.35, 0.7  # a knob level at most LOW, or at least HIGH, covers that end of an axis
TRAPS = {"symmetry": "interchangeable elements or tied choices (report their share as measures[\"symmetry\"])",
         "misleading": "choices that look best locally but are not in the witness (report their share as "
                       "measures[\"misleading\"])"}


def _a6_folder(run, side: str) -> Path:
    """A6's folder of a side: the first side's is cases/, where the coordinator's gate, ladder and coverage look."""
    return run.ctx.run_dir / "cases" if side == config.SIDES[0] else run.ctx.run_dir / "cases" / side


def _a6_context(run, side: str, *, calls: dict | None = None, **data) -> Context:
    """The team's Context with A6 on `side`'s pinned model and `data` over its [data] settings."""
    settings = copy.deepcopy(run.ctx.settings)
    model = config.paired_pair(settings.paired)[side]
    settings.models_by_role |= {"a6": [model], "generator": [model]}
    settings.data = dict(settings.data or {}) | data
    shared = {f.name: getattr(run.ctx, f.name) for f in fields(Context)}
    return SessionContext(**shared | {"settings": settings, "budget": Share(run.ctx.budget, calls or {})})


def _train(run) -> list[Case]:
    return [Case.from_dict(c) for c in (run.st.get("cases") or {}).get(TRAIN, [])]


def coverage_plan(run) -> dict:
    """The one plan and what the development cases cover of it: {"cells": [{"id", "text", "cases": count}],
    "uncovered": [cells]}. Cells: both ends of size, density and tightness; every constraint family and optional field
    of the schema and of either side's analysis; symmetry; misleading choices (the generators' own measures). Counts
    and features only. Written to PLAN."""
    train = _train(run)
    records = dict(run.scale_records())
    for side in config.SIDES:
        folder = _a6_folder(run, side)
        for part in (folder / "train", *(folder / "adversarial").glob("*")):
            records |= instances.records(part)
    names = {c.name for c in train}
    records = [r for name, r in records.items() if name in names]
    cells = []

    def cell(name: str, text: str, count: int) -> None:
        cells.append({"id": name, "text": text, "cases": count})

    for axis in AXES:
        levels = [r["levels"][axis] for r in records if isinstance((r.get("levels") or {}).get(axis), (int, float))]
        cell(f"{axis}:low", f"{axis} level at most {LOW}", sum(v <= LOW for v in levels))
        cell(f"{axis}:high", f"{axis} level at least {HIGH}", sum(v >= HIGH for v in levels))
    seen = set()
    for side in config.SIDES:
        spec = a6.load_spec(_a6_folder(run, side) / "a6") or a6.Spec(features=[])
        rows, features = coverage.case_features(
            run.p, run.ctx, train, detector=spec.detector or None,
            features=[f for f in spec.features if f.get("source") == "statement"])
        for feature in features:
            name = feature["id"] if feature.get("source") == "schema" else f"{side}:{feature['id']}"
            if name not in seen and feature.get("required", True) and feature.get("kind") in coverage.REQUIRED_KINDS:
                seen.add(name)
                cell(name, str(feature.get("text"))[:300], sum(feature["id"] in r["features"] for r in rows.values()))
    for trap, text in TRAPS.items():
        shares = [(r.get("measures") or {}).get(trap) for r in records]
        cell(trap, text, sum(isinstance(v, (int, float)) and v > 0 for v in shares))
    plan = {"cells": cells, "uncovered": [c for c in cells if not c["cases"]]}
    run.ctx.save(PLAN, plan)
    return plan


def _uncovered_knobs(uncovered: list[dict]) -> list[dict]:
    """TRAIN knob levels aimed at the uncovered ends of the axes (feature-rich and hard, so that optional constraints,
    symmetry and decoys are active in each); at least one."""
    base = {"size": 0.3, "density": 0.5, "tightness": 0.6, "hardness": 0.9, "features": "all"}
    ends = [c["id"].split(":") for c in uncovered if c["id"].split(":")[0] in AXES]
    lows, highs = ({axis: level for axis, end in ends if end == name} for name, level in (("low", 0.1), ("high", 0.9)))
    return [base | levels for levels in (lows, highs) if levels] or [base]


def training_cases(run) -> list[Case]:
    """Both sides' TRAIN cases, one generator each on the one plan: the first side's (with _Run.scale_train's sizes, the
    registry's failure shapes included), then the second's, asked by feature for what the plan still lacks. Recorded
    as the team's TRAIN set and in state "a6"; a side already built is not asked again. A side that gives no cases is
    recorded as a gap; the other side's cases stand. After prepare(), whose verifiers judge the witnesses."""
    built_by = run.st.setdefault("a6", {})
    todo = [s for s in config.SIDES if not ((built_by.get(s) or {}).get("cases")
                                            and (_a6_folder(run, s) / "train" / "generator.py").is_file())]
    for side in todo:
        folder, first = _a6_folder(run, side), side == config.SIDES[0]
        uncovered = coverage_plan(run)["uncovered"]
        # the first side leaves the second its half of A6's calls
        ctx = _a6_context(run, side, calls=_part(run.ctx.budget, "a6", len(config.SIDES)) if first else {},
                          **({} if first else {"train": _uncovered_knobs(uncovered)}))
        try:
            spec = a6.analyse(run.p, ctx, out_dir=folder / "a6")
            spec.indicators["cover these first"] = "; ".join(
                c["text"] for c in uncovered if not first or c["id"] in TRAPS)[:2000]
            built = a6.build(run.p, ctx, out_dir=folder, seed=run._a6_seed() + A6_SEED[side], spec=spec)
            if first:
                built = run.scale_train(built, ctx)
            cases = run.a6_cases(built)
            register(run, cases)
        except Exception as error:  # noqa: BLE001 - an outage or a failed generator is a gap in the plan, recorded
            if run.out_of_time():
                raise
            built_by[side] = {"cases": 0, "why": f"{type(error).__name__}: {str(error)[:300]}"}
            run.event("A6", f"no training cases from {side}", why=built_by[side]["why"])
            continue
        built_by[side] = {"cases": len(cases), "calls": ctx.budget.used.get("a6", 0)}
        _join_train(run, cases)
    if todo:
        run.event("A6", "one coverage plan", why=f"{len(_train(run))} training case(s) from {built_by}; uncovered: "
                  f"{[c['id'] for c in coverage_plan(run)['uncovered']]}")
    return _train(run)


def _join_train(run, cases: list[Case], adversarial: dict | None = None) -> None:
    """Add to the team's TRAIN set (_Run.record_datasets replaces it), one case per canonical content. A known case that
    a loop returns as a defeat takes its mark."""
    run.record_datasets(_unique([*cases, *_train(run)], set()), adversarial or {})


def probe(run, solvers: dict[str, Candidate], *, required: Required | None = None, until: float | None = None) -> dict:
    """Both generators' adversarial loops (a6.challenge) against each solver, the first of `solvers` first: the baseline
    before expensive search, promising variants later. `until`: the development deadline (time.time()), shared evenly by
    the loops still to run. A solver's bytes meet each generator once. Returns {"version", "blocked", "training",
    "held", "incomplete": [{"solver", "side", "why"}], "uncovered"}: `incomplete` probes show nothing about a solver.
    After it, recheck() every affected solver and the control when the version moved."""
    required = required or Required(run.ctx.run_dir)
    training_cases(run)
    done = run.st.setdefault("probes", {})
    out: dict = {"blocked": [], "advisory": [], "training": [], "held": [], "incomplete": []}
    todo = [(label, cand, side) for label, cand in solvers.items() for side in config.SIDES
            if f"{run.exact_sha(cand)}:{side}" not in done]
    for k, (label, cand, side) in enumerate(todo):
        left = min(run.ctx.budget.remaining_s(), (until or float("inf")) - time.time()) / (len(todo) - k)
        try:
            result = _challenge(run, cand, side, left)
        except Exception as error:  # noqa: BLE001 - no probe is no evidence about the solver
            out["incomplete"].append({"solver": label, "side": side,
                                      "why": f"{type(error).__name__}: {str(error)[:200]}"})
            continue
        found = _absorb(run, required, cand, side, result)
        for name in ("blocked", "advisory", "training", "held"):
            out[name] += found.get(name, [])
        done[f"{run.exact_sha(cand)}:{side}"] = {
            "solver": label, "probes": len(result["rows"]), "calls": result["calls"],
            **{n: len(found.get(n, [])) for n in ("blocked", "advisory", "training", "held")}}
        run.save()
    out |= {"version": required.version, "uncovered": [c["id"] for c in coverage_plan(run)["uncovered"]]}
    run.event("A6", "probed", why=f"{len(todo) - len(out['incomplete'])} of {len(todo)} probe(s); blocked "
              f"{out['blocked']}, {len(out['advisory'])} advisory, {len(out['held'])} held; required list version {out['version']}"
              + (f"; incomplete: {out['incomplete'][:3]}" if out["incomplete"] else ""))
    return out


def _challenge(run, cand: Candidate, side: str, seconds: float) -> dict:
    """One bounded adversarial loop; raises when it measured nothing. Every input is on the exposure record before
    the solver runs on it, so an interrupted loop leaves none unrecorded."""
    folder = _a6_folder(run, side)
    code = folder / "train" / "generator.py"
    if not code.is_file():
        raise RuntimeError("this side has no generator")
    if seconds < MIN_PROBE_S:
        raise RuntimeError("the development deadline leaves no time")
    adversary = dict((run.ctx.settings.data or {}).get("adversary") or {})
    adversary["minutes"] = min(float(adversary.get("minutes", a6.ADVERSARY["minutes"])), seconds / 60.0)
    source = run.exact.get(cand.id) or engine.compose(cand.solver, cand.strengthening)
    out = folder / "adversarial" / run.exact_sha(cand)[:12]
    spec = a6.load_spec(folder / "a6") or a6.Spec(features=[])

    def expose(cases: list[Case], generator: str) -> None:
        register(run, [replace(c, kind=TRAIN) for c in cases], generator=digest(generator))

    result = a6.challenge(run.p, _a6_context(run, side, adversary=adversary), spec, code.read_text(), source,
                          out_dir=out, seed=run._a6_seed() + A6_SEED[side], expose=expose)
    expose([*result["train"], *result["twins"]], result["generator"])
    if not result["rows"]:
        raise RuntimeError("no probe was measured: " + "; ".join(result["notes"])[:200])
    return result


def _absorb(run, required: Required, cand: Candidate, side: str, result: dict) -> dict:
    """File a loop's defeats under the frozen advisory policy. A quality gap is training evidence, a row the
    checker or the host lost is measured again and held when still lost. Only the loop's sample of them ("train") trains
    the searches, and there only the first kind keeps the "defeat" mark that makes a case a blocker
    (_Run.block_defeats)."""
    train = result["train"]
    # Older A6 results lost the origin on probes outside the training sample. Keep it even on remeasurement.
    every = [*train, *(replace(c, expected=dict(c.expected or {}) | {"a6_probe": True})
                       for c in result.get("unsampled", []))]
    failed = [c for c in every if c.expected.get("class") in feasibility.FEASIBILITY]
    gaps = [c for c in every if c.expected.get("class") == feasibility.GAP]
    lost = [c for c in every if c not in failed and c not in gaps]
    held = []
    if lost:
        again = triage(run, lost, measured(run, cand, lost, f"probe-{side}"))
        failed, gaps = failed + again["block"], gaps + again["training"]
        held = [{"case": c.name, "why": "no measurement (checker or host failure)"} for c in again["unmeasured"]]
    unmarked = [replace(c, expected={k: v for k, v in c.expected.items() if k not in ("defeat", "class")})
                for c in train if c not in failed]
    _join_train(run, [*(c for c in failed if c in train), *unmarked, *result["twins"]], result)
    found = block(run, required, failed, f"A6 ({side}) defeated solver {run.exact_sha(cand)[:12]}") if failed else \
        {"added": [], "held": []}
    return {"blocked": found["added"], "advisory": found.get("advisory", []),
            "training": [c.name for c in gaps if c in train], "held": held + found["held"]}
