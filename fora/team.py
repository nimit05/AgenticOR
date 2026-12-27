"""The development coordinator of a combined run (docs/COMBINED.md, "The team coordinator").

One problem, one formulation, one working baseline, one portfolio. Team is the ordinary coordinator
(fora.coordinator._Run) with four things of its own; every checkpoint, gate, search and comparison is inherited:

    author()    who writes: each author call becomes a task of the queue (fora.tasks), cast to one side, and what it
                returns is a private DRAFT that names its writer, its calls and the accepted program it started from
    review()    who reviews: always the side opposite the writer, in a context of its own; a review whose provider is
                out leaves the draft pending
    settle()    what counts: a draft becomes a program others may build on only after the required list passed, the
                opposite family reviewed its complete net change and the ledger accepted it (fora.changes)
    the flow    two independent formulations reconciled; the incumbent's copy, a recorded seed or a new build as the
                baseline; probes before search; A3 and A4 on opposite sides, which swap at each phase; a different
                method when a phase brings nothing; up to [combined] nominees from the whole portfolio

Nothing here compares on validation, releases or publishes: that is the final step's (fora.paired.finalize).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

from fora import (changes, combined, config, coordinator, evolve_store, experience, feasibility, lessons, llm, registry,
                  tasks, team_evidence)
from fora.agents import a1_formulation as a1
from fora.agents import a3_evolution as a3
from fora.agents import a5_checker as a5
from fora.types import (HOLD, PASS, PUBLIC, REVISE, TRAIN, BudgetExceeded, Candidate, Case, Context, Finding,
                        Formulation, Report, Review)

PROBE_SHARE = 4  # A6's loops against one set of solvers take at most 1/PROBE_SHARE of the time left
SEED_TRIES = 2  # recorded seeds whose lineage is reviewed before a build starts from the formulation
SETTLE_ROUNDS = 3  # times a draft is checked again because the required list moved while it was under review
APPROVED = "a1/approved.json"  # the last formulation that passed C0
POLL_S = 15.0  # the longest sleep while both providers, or a reviewer, are out
INPUTS = {"a1": ("statement", "schemas", "dossier", "lessons"), "literature": ("statement",),
          "a2": ("statement", "formulation", "accepted parent", "development cases", "lessons"),
          "a3": ("formulation", "accepted parent", "training cases", "lessons"),
          "a4": ("formulation", "accepted parent", "training cases", "lessons")}


class NoParent(RuntimeError):
    """Work on a draft moved to the other side and there is no accepted program to start it from."""


class SideOut(BudgetExceeded):
    """The provider of a side whose work is not handed over is out. Like a spent budget, it ends that work and keeps
    what was found so far."""


def _outage(error: BaseException | None) -> bool:
    """Whether a provider that answers nothing caused `error`."""
    while error is not None:
        if isinstance(error, SideOut) or getattr(error, "outage", False):
            return True
        error = error.__cause__ or error.__context__
    return False


def _unavailable(*_args, **_kw):
    raise llm.LLMError("the reviewer's provider is out")


def _hold(checkpoint: str, subject: str, why: str) -> Review:
    return Review(checkpoint, HOLD, subject, findings=[Finding(observation=why, owner="A5", severity="major")])


def _parts(family: str) -> set[str]:
    """"cp-sat + matheuristic" -> its families."""
    return {part.strip().lower() for part in family.split("+")} - {""}


def _candidates(out) -> list[Candidate]:
    """The programs among what an author call returned."""
    return [out] if isinstance(out, Candidate) else [c for c in out if isinstance(c, Candidate)] \
        if isinstance(out, (list, tuple)) else []


class Team(coordinator._Run):
    C1_HOLD_ADVANCES = False

    def __init__(self, problem, ctx: Context, state: dict | None = None):
        super().__init__(problem, team_evidence.private_context(ctx), state)
        self.policy_ = combined.policy(ctx.settings)
        self.ctx.experience = self.pin.get("experience") if self.policy_.continuity else None
        self.b = dict(self.b) | {"same_failure_limit": self.policy_.stall_repeats}
        self.cast = tasks.Cast(ctx.settings, ctx.run_dir)
        self.required_list = team_evidence.Required(ctx.run_dir)
        self.pair = changes.pair_of(self)
        self.stage = "baseline"  # what the open tasks are for: the "strategy" of the queue's records
        self.pool_name = "build"  # the A2 pool of construction and repair now ("alternative" for a different method)
        self.repairing = False  # the baseline in force is defeated and being repaired
        self.verified_alternative: dict | None = None  # the entry of a different method that passed C2
        self.sides: dict[str, str] = {}  # of the present search phase: who evolves (a3), who does the mathematics (a4)
        self.mathematics: list[str] = []  # A4's answered calls of the present phase: C, HC, R and HR contain its work
        self.avoid: tuple[str, ...] = ()  # sides that stalled on the present failure
        self.reviewing: Candidate | None = None  # the program of the last C1 or C2
        self.failure: tuple | None = None  # (candidate, review, report) of the last C1 or C2
        self.line_reports: dict[str, Report] = {}
        self.resumed = False
        self._ledger: changes.Ledger | None = None

    # ----------------------------------------------------------------------------------------- accepted programs

    @property
    def ledger(self) -> changes.Ledger:
        if self._ledger is None:
            self._ledger = changes.Ledger.of(self)
        return self._ledger

    @property
    def drafts(self) -> dict[str, dict]:
        """Candidate id -> {"writer", "calls", "base" (the accepted program its net change starts from; None: nothing),
        "start" (that program's candidate id)}."""
        return self.st.setdefault("drafts", {})

    @property
    def pending(self) -> dict[str, dict]:
        """Subject -> {"checkpoint", "reviewer", "purpose" ("baseline", "repair" or "alternative")} of what waits for a
        reviewer whose provider is out."""
        return self.st.setdefault("pending", {})

    def covered(self, sha: str) -> bool:
        return self.ledger.coverage(sha).ok

    def solution(self, candidate_id: str) -> Candidate:
        return self.candidate({"path": f"solutions/{candidate_id}/candidate.json"})

    def base_sha(self, cand: Candidate) -> str:
        """The program that is measured for `cand` and that its changes start from: a seed's exact bytes, else its
        composition (adopt_loader)."""
        return self.exact_sha(cand)

    def draft_of(self, cand: Candidate | None) -> dict | None:
        """The draft record of a program that is not accepted yet."""
        if cand is None or self.covered(self.base_sha(cand)):
            return None
        return self.drafts.get(cand.id)

    def note_draft(self, cand: Candidate, *, writer: str, calls: list[str], start: Candidate | None) -> None:
        """Record who wrote `cand`. From another draft of the same writer it stays one net change from that draft's own
        accepted base: a private draft is never a parent."""
        if self.covered(self.sha_of(cand)):
            return
        before = self.draft_of(start)
        if before is not None and before["writer"] == writer:
            row = before | {"calls": list(dict.fromkeys([*before["calls"], *calls]))}
        else:
            row = {"writer": writer, "calls": list(dict.fromkeys(calls)), "start": start.id if start else None,
                   "base": self.base_sha(start) if start else None}
        cand.parent = row["base"][:12] if row["start"] in self.st.get("roots", {}) else row["start"]
        with self.lock:
            self.drafts[cand.id] = row
        self.store(cand)

    def verified(self, cand: Candidate) -> tuple[dict, Review | None]:
        """The development checks every accepted program passed: the public, tiny and gate cases and the present
        required list, a counterexample its reviewer just reproduced included. Returns (evidence, None), or a REVISE
        (its own confirmed failures) or a HOLD (no measurement)."""
        self.sync_required()
        version = self.required_list.version
        cases = [*self.p.public, *self.kit.tiny, *self.gate_cases()]
        report = team_evidence.measured(self, cand, cases, "accept")
        rows = {r.case: r for r in report.results}
        failed = {r.case for r in report.of(PUBLIC) if r.measured and not r.ok} | set(
            self.blocking_failures(report, cases=cases))
        unmeasured = [c.name for c in cases if c.name not in rows or not rows[c.name].measured]
        row = team_evidence.recheck(self, self.required_list, {cand.id: cand})[cand.id]
        failed |= set(row["failed"])
        if failed:
            why = f"it fails required cases {sorted(failed)[:8]}"
            return {}, Review("CR", REVISE, cand.id, feedback={"A2": why}, findings=[
                Finding(observation=why, owner="A2", severity="critical", confirmed=True)])
        if unmeasured or not row["complete"]:
            return {}, _hold("CR", cand.id, f"no measurement on {[*unmeasured, *row['unmeasured']][:8]}")
        return {"passed": True, "required_version": version, "required_digest": self.required_list.digest,
                "cases": len(cases) + len(self.required_list.cases)}, None

    def sync_required(self) -> None:
        """Require what the kit and the registry gained: reproduced counterexamples, disclosed stress failures."""
        problems = team_evidence.reconcile(self, self.required_list)["problems"]
        if problems:
            self.event("required", "registry evidence unavailable", why="; ".join(problems)[:400])

    def settle(self, cand: Candidate, checkpoint: str) -> Review | None:
        """Make `cand` an accepted program: None, or the review that says why not. Its checks run on the required list
        in force when it is accepted; a list that moves meanwhile is checked again."""
        sha, review = self.base_sha(cand), None
        for _ in range(SETTLE_ROUNDS):
            evidence, problem = self.verified(cand)
            if problem is not None or self.covered(sha):
                return problem
            held = self.formulation_held(cand)
            if held:
                return _hold("CR", cand.id, held)
            draft = self.drafts.get(cand.id)
            if draft is None:
                return _hold("CR", cand.id, "nobody is recorded as its writer: an unreviewed edit")
            base, held = draft["base"], self.parent_held(cand)
            if held:
                return _hold("CR", cand.id, held)
            if review is None:
                review = self.change_review(cand, draft, evidence)
                if review.decision != PASS:
                    return review
            if self.required_list.version != evidence["required_version"]:
                continue
            try:
                self.ledger.accept(cand, writer=draft["writer"], calls=draft["calls"], review=review,
                                   checkpoint=checkpoint, evidence=evidence, parents=[base] if base else [])
            except changes.Damaged:
                raise
            except changes.Refused as error:
                return _hold("CR", cand.id, f"the change was refused: {error}")
            self.event("change", "accepted", why=f"{cand.id} by {draft['writer']} from {(base or 'nothing')[:12]} "
                       f"({checkpoint}, required list v{evidence['required_version']})")
            return None
        return _hold("CR", cand.id, "the required list kept moving while it was under review")

    def change_review(self, cand: Candidate, draft: dict, evidence: dict) -> Review:
        """The opposite family's review of the complete net change (fora.changes.review_change), as a task."""
        task = self.review_task("CR", cand.id, draft["writer"], [draft["base"]] if draft["base"] else [])
        if self.start(task) is None:
            self.set_pending(cand.id, "CR", draft["writer"])
            return _hold("CR", cand.id, "the reviewer's provider is out: the draft waits")
        job = self.cast.context(self.ctx, draft["writer"], task=task)
        try:
            review = changes.review_change(self, draft["base"], cand, writer=draft["writer"], ctx=job,
                                           formulation=self.reviewed, evidence=evidence)
        except Exception as error:
            self.cast.queue.fail(task, str(error)[:300], type(error).__name__)
            raise
        self.close_review(task, review, cand.id, "CR")
        self.keep_witnesses(review)  # an instance that made the program fail
        return review

    def accept_change(self, review: Review, cand: Candidate, checkpoint: str) -> Review:
        """`review`, a PASS, once the change behind `cand` is accepted; otherwise what stands in its way."""
        record = self.last_record
        found = self.settle(cand, checkpoint)
        self.last_record = record  # `review`'s, whatever settle() had reviewed
        if found is None:
            return review
        if cand.id in self.pending:
            self.pending[cand.id]["checkpoint"] = checkpoint
        self.event("change", "not accepted", decision=found.decision, why=f"{cand.id}: "
                   + "; ".join(f.observation for f in found.findings)[:400])
        return replace(review, decision=found.decision, findings=[*review.findings, *found.findings],
                       feedback=dict(review.feedback) | found.feedback)

    def hand_off(self, cand: Candidate) -> Review | None:
        """Before a draft becomes part of another program it passes its own C3, against its parent on the development
        cases, and is accepted: None, or the review that says why not."""
        draft, self.part_waits = self.draft_of(cand), False
        if draft is None:
            return self.settle(cand, "C3")  # accepted already, or an edit nobody is recorded for
        parent, dev = self.solution(draft["start"]) if draft["start"] else self.candidate(self.st["baseline"]), \
            self.dev_cases()
        known = {c.id: report for c, report in self.compared.values()}
        before, after = (known.get(c.id) or team_evidence.measured(self, c, dev, "hand-off") for c in (parent, cand))
        refs, names = before.objectives(), {c.name for c in dev if c.kind in (PUBLIC, TRAIN)}
        scores = {c.id: self.dev_score(r, refs, names) for c, r in ((parent, before), (cand, after))}
        waited = cand.id in self.pending
        review = self.review(
            "C3", a5.review_candidate, self.p, self.kit, parent, cand,
            {"candidate": after.to_dict(), "incumbent": before.to_dict(), "incumbent_id": parent.id,
             "references": {k: v for k, v in refs.items() if k in names}, "proposed": "a part of another candidate",
             "outcome": "development comparison (no validation case)", "judgement": f"development scores {scores}"},
            self.ctx, checkpoint="C3", formulation=self.reviewed, cases=dev, subject=cand.id, author=cand.origin,
            artifact=cand)
        self.part_waits = review.decision != PASS and cand.id in self.pending
        with self.lock:
            if not waited:  # only what contains it waits: by itself it was not proposed
                self.pending.pop(cand.id, None)
            elif review.decision == PASS and cand.id in self.pending:
                self.pending[cand.id]["passed"] = self.last_record  # its own question is answered (reviewers_back)
        return None if review.decision == PASS else review

    def parent_held(self, cand: Candidate) -> str | None:
        """Why the draft `cand` starts from may not be built on; an unreviewed one is reviewed now."""
        draft = self.drafts.get(cand.id)
        if draft is None or not draft["base"] or self.covered(draft["base"]):
            return None
        found = self.hand_off(self.solution(draft["start"]))
        return found and f"its parent {draft['start']} was not accepted: " + "; ".join(
            f.observation for f in found.findings)[:300]

    def parent_waits(self, cand: Candidate) -> str | None:
        """The writer of the draft `cand` starts from when its hand-off left that draft to be asked about again."""
        return self.drafts[self.drafts[cand.id]["start"]]["writer"] if self.part_waits else None

    def component_blockers(self, rows: list[dict]) -> None:
        """HC, A4's cuts on A3's improvement, must beat both parts, not only their common parent."""
        measured = {r["variant"]: r for r in rows if not r["skipped"]}
        both, parts = measured.get("HC"), [r for v, r in measured.items() if v in ("H", "C") and not r["blockers"]]
        best = max(parts, key=lambda r: r["score"], default=None)
        if both and best and both["score"] - best["score"] <= self.policy.min_gain:
            both["blockers"].append(f"development score {both['score']} not above its part {best['variant']}'s "
                                    f"{best['score']} by more than {self.policy.min_gain}")

    # ------------------------------------------------------------------------------------------- the formulation

    @property
    def c0_waits(self) -> bool:
        return self.reviewed is not None and f"formulation v{self.reviewed.version}" in self.pending

    def refused_formulation(self) -> str | None:
        """Why nothing is built: C0 ended without a PASS. While C0 waits for its reviewer drafts may be written."""
        found = self.st.get("formulation") or {}
        if self.reviewed is not None and (self.c0_waits or (found.get("c0"), found.get("version")) == (
                PASS, self.reviewed.version)):
            return None
        return f"no formulation passed C0 (v{found.get('version')}: {found.get('c0')})"

    def formulation_held(self, cand: Candidate) -> str | None:
        """Why no program counts now: its formulation has no C0 PASS. A C0 that waited is asked as soon as its reviewer
        is back; a draft judged on the version before its correction goes through its checkpoints again."""
        before = self.reviewed
        if self.c0_waits:
            self.ask_c0()
        if self.refused_formulation():
            return self.refused_formulation()
        if self.c0_waits or self.reviewed.version != before.version:
            self.set_pending(cand.id, "C2", self.writer_of("", cand))
            return "C0 waits for its reviewer" if self.c0_waits else "C0 corrected the formulation: C2 again"
        return None

    def ask_c0(self) -> None:
        if self.cast.available(self.pending[f"formulation v{self.reviewed.version}"]["reviewer"]):
            self.set_reviewed(*self.c0(self.reviewed))

    def set_reviewed(self, formulation: Formulation, review: Review) -> None:
        """A refused revision leaves the last approved formulation in force."""
        approved = self.ctx.run_dir / APPROVED
        if review.decision == PASS:
            self.ctx.save(APPROVED, formulation.to_dict())
        elif f"formulation v{formulation.version}" not in self.pending and approved.is_file():
            self.event("C0", "revision refused", why=f"v{formulation.version}: {review.decision}: the approved version "
                                                     "stays in force")
            formulation = Formulation.from_dict(json.loads(approved.read_text()))
            review = Review("C0", PASS, f"formulation v{formulation.version}")
        super().set_reviewed(formulation, review)

    # ---------------------------------------------------------------------------------------------------- writing

    def pause(self, what: str, longest: float | None = None) -> None:
        """Wait a moment (at most `longest`, by default POLL_S) for a provider; the development deadline ends the
        waiting."""
        left = self.ctx.budget.remaining_s()
        if left <= 0:
            raise BudgetExceeded(f"{what}: the providers stayed out until the development deadline")
        out = [t - time.time() for t in self.cast.queue.board().out.values()]
        time.sleep(max(0.05, min([longest or POLL_S, left, *(t for t in out if t > 0)])))

    def choose(self, role: str, **kw) -> str:
        while True:
            try:
                return self.cast.writer(role, **kw)
            except tasks.NoWriter:
                self.pause(role)

    def start(self, task: tasks.Task) -> tasks.Task | None:
        return self.cast.queue.take(lambda t, board: t.id == task.id and self.cast.ready(t, board))

    def begun(self, task: tasks.Task) -> tasks.Task:
        """`task`, started; or the one that replaced it because its writer's provider is out."""
        while True:
            entry = self.cast.queue.board().entries[task.id]
            if entry.replaced_by:
                task = self.cast.queue.board().entries[entry.replaced_by].task
                continue
            found = self.start(task)
            if found is not None:
                return found
            if not any(new.replaces == task.id for new in self.cast.hand_over()):
                self.pause(f"{task.role} ({task.strategy})")

    def approved(self, start: Candidate | None) -> Candidate | None:
        """The accepted program behind `start`: what the other side gets instead of a draft."""
        draft = self.draft_of(start)
        if draft is None:
            return start
        if not draft["start"]:
            raise NoParent(f"{start.id} is a draft from nothing: the other writer builds anew")
        return self.approved(self.solution(draft["start"]))

    def author(self, role: str, work, *, start: Candidate | None = None, purpose: str = "build"):
        """One author call as a task of the queue (coordinator._Run.author). A search and its integration belong to the
        phase's sides. A repair stays with its draft's writer until it stalls or its provider is out; then the other
        side starts from the accepted program."""
        if purpose in ("search", "integrate"):
            side, fixed = self.sides["a3" if role == "a3" else "a4"], True
            if purpose == "integrate" and self.draft_of(start) is not None:  # the writer reads it: a handoff
                held = self.hand_off(start)
                if held is not None:
                    raise NoParent(f"{start.id} was not accepted: "
                                   + "; ".join(f.observation for f in held.findings)[:200])
        elif purpose == "model" and self.st.get("formulator"):
            side, fixed = self.st["formulator"], False
        else:
            draft, fixed = self.draft_of(start), False
            stay = draft["writer"] if draft else None
            side = self.choose(role, avoid=self.avoid, prefer=stay)
            if draft and side != stay:
                start = None if purpose == "fallback" else self.approved(start)
        out, job = self.write(role, work, side=side, start=start, purpose=purpose, fixed=fixed)
        if role == "a4":
            self.mathematics += job.calls
        elif purpose == "model" and self.st.get("formulator"):
            self.st["formulator"] = job.side
        return out

    def write(self, role: str, work, *, side: str, start: Candidate | None, purpose: str, fixed: bool) -> tuple:
        """(what `work` returned, the job that did it). `fixed`: the work belongs to `side` and is never handed over."""
        base = self.draft_of(start)
        parent = base["base"] if base else self.base_sha(start) if start else None
        stop = llm.LLMError if purpose == "integrate" else SideOut  # a failed integration costs its variant only
        pool = {"build": self.pool_name, "integrate": "integrate"}.get(purpose) if role == "a2" else None
        avoid = (combined.opposite(side),) if fixed else self.avoid
        task = self.cast.queue.add(
            problem=self.p.slug, kind=purpose, role=role, strategy=self.stage, writer=side, pool=pool, avoid=avoid,
            parents=[parent] if parent else [], required_version=self.required_list.version,
            inputs=INPUTS.get(role, ()), expected="a formulation" if role in ("a1", "literature") else "drafts")
        while True:
            if fixed and not self.cast.available(side):
                raise stop(f"{side}'s provider is out: its {purpose} waits for a later phase")
            task = self.begun(task)
            if task.writer != side:
                side = task.writer
                try:
                    start = None if purpose == "fallback" else self.approved(start)
                except NoParent as error:
                    self.cast.queue.fail(task, str(error), "no accepted parent")
                    raise
            job = self.cast.context(self.ctx, side, task=task)
            try:
                out = work(job, start)
                if role == "a1":  # C0 is asked of the side opposite this writer: another model's answer is refused
                    changes.writer_models(self.ctx.run_dir, job.calls, self.pair[side])
            except Exception as error:
                if not isinstance(error, BudgetExceeded) and not fixed and not self.cast.available(side):
                    self.cast.queue.release(task, f"its provider is out: {str(error)[:200]}")
                    continue
                self.cast.queue.fail(task, str(error)[:300], type(error).__name__)
                if fixed and not isinstance(error, BudgetExceeded) and not self.cast.available(side):
                    raise stop(f"{side}'s provider went out during its {purpose}: {str(error)[:200]}") from error
                raise
            break
        self.finish(task, _candidates(out))
        extra = self.mathematics if purpose == "integrate" else []
        for cand in _candidates(out):
            self.note_draft(cand, writer=side, calls=[*extra, *job.calls], start=start)
        return out, job

    def finish(self, task: tasks.Task, found: list[Candidate]) -> None:
        """Commit a task against the parents and the required list in force now. When only the list moved the work is
        re-issued under the new version, for its writer and without a provider: it is done (settle() tests every
        draft). A parent that is gone ends it: Stale."""
        result = {"candidates": [c.id for c in found]}
        while True:
            parents = [p for p in task.parents if self.standing(p)]
            version = self.required_list.version
            try:
                return self.cast.queue.commit(task, result=result, parents=parents, required_version=version)
            except tasks.Stale:
                if sorted(parents) != sorted(task.parents):
                    raise
                again = self.cast.queue.reissue(task, "retest on the new required list", required_version=version)
                task = self.cast.queue.take(lambda t, _board, new=again.id: t.id == new)

    def standing(self, sha: str) -> bool:
        """Whether a declared parent may still be built on: accepted, or a draft its own writer goes on with."""
        return self.covered(sha) or any(self.sha_of(self.solution(cid)) == sha for cid in self.drafts)

    def build(self, method, *, how: str = "build") -> Candidate | None:
        """A build after a repeated failure goes to the other writer: from the last accepted version when there is one,
        with the failing cases and the diagnostics, else afresh from the formulation."""
        if how != "rebuild" or self.failure is None:
            return super().build(method, how=how)
        cand, review, report = self.failure
        draft = self.drafts.get(cand.id)
        with self.avoiding((draft["writer"],) if draft else ()):
            if draft and draft["start"]:
                return super().repair(self.approved(self.solution(draft["start"])), review, report, how=how)
            return super().build(method, how=how)

    @contextmanager
    def avoiding(self, sides: tuple[str, ...]):
        before, self.avoid = self.avoid, tuple(sides)
        try:
            yield
        finally:
            self.avoid = before

    def integrate(self, solver: Candidate, module) -> tuple[Candidate | None, str]:
        """The admitted cuts added to `solver`: the module's code, so its writer's change."""
        cand, why = super().integrate(solver, module)
        if cand is not None:
            self.note_draft(cand, writer=self.sides["a4"], calls=self.mathematics, start=solver)
            draft = self.drafts.get(cand.id)
            if draft and draft["start"] != solver.id and not self.covered(self.base_sha(solver)):
                # the mathematics' writer also wrote `solver`: still its own accepted step, reviewed apart
                draft |= {"start": solver.id, "base": self.sha_of(solver), "calls": list(self.mathematics)}
                cand.parent = solver.id
                self.store(cand)
        return cand, why

    # -------------------------------------------------------------------------------------------------- reviewing

    def writer_of(self, author: str, artifact: Candidate | None) -> str:
        """The side whose work is reviewed."""
        if artifact is not None:
            if artifact.id in self.drafts:
                return self.drafts[artifact.id]["writer"]
            families = self.ledger.coverage(self.base_sha(artifact)).families  # a recorded solver
            return next((s for s in config.SIDES if families and config.family(self.pair[s]) == families[0]),
                        config.SIDES[0])
        return self.sides["a4"] if author == "A4" else self.st.get("formulator") or config.SIDES[0]

    def review_task(self, checkpoint: str, subject: str, writer: str, parents: list[str]) -> tasks.Task:
        """The task of one review. A subject has one: the one still waiting is re-issued for the present checkpoint."""
        expected = f"review of {subject}"
        now = {"strategy": checkpoint, "parents": tuple(parents), "required_version": self.required_list.version}
        for old in self.cast.queue.open():
            if old.kind == tasks.REVIEW and old.expected == expected:
                return self.cast.queue.reissue(old, f"asked again at {checkpoint}", **now)
        return self.cast.queue.add(problem=self.p.slug, kind=tasks.REVIEW, role="a5", writer=writer, expected=expected,
                                   inputs=("the change", "disclosed evidence"), **now)

    def set_pending(self, subject: str, checkpoint: str, writer: str) -> None:
        with self.lock:
            self.pending[subject] = {
                "checkpoint": checkpoint, "reviewer": combined.opposite(writer),
                "purpose": "alternative" if self.pool_name == "alternative" else
                "repair" if self.repairing else "baseline"}

    def close_review(self, task: tasks.Task, review: Review, subject: str, checkpoint: str) -> None:
        """Commit a review, or give it back when its provider gave no answer. A nominee that waited for its C3 or C4
        still waits after a PASS, its change review's included: until ask_again() has nominated it, or
        reviewers_back() withdraws it."""
        if review.decision == HOLD and not self.cast.available(task.reviewer):
            self.cast.queue.release(task, "the reviewer's provider is out")
            self.set_pending(subject, checkpoint, task.writer)
            return
        self.cast.queue.commit(task, result={"decision": review.decision}, parents=task.parents,
                               required_version=task.required_version)
        with self.lock:
            if review.decision != PASS or self.pending.get(subject, {}).get("checkpoint") not in ("C3", "C4"):
                self.pending.pop(subject, None)

    def review(self, checkpoint: str, fn, /, *args, subject: str, author: str, artifact: Candidate | None = None,
               **kw) -> Review:
        """A review by the side opposite the writer. A C3 or C4 PASS of a program also has its change accepted; C2 does
        so after the blocking check (enforce_blocking). A REVISE there stays with the bytes: they are not asked about
        again, and nothing that contains them is."""
        if artifact is not None and checkpoint in ("C3", "C4"):
            sha, vetoes = self.base_sha(artifact), self.st.setdefault("vetoes", {})
            held = f"{vetoes[sha]} asked for changes to these bytes" if sha in vetoes else self.parent_held(artifact)
            if held:
                away = None if sha in vetoes else self.parent_waits(artifact)
                if away:  # asked again, its parent first, when the parent's reviewer is back
                    self.set_pending(subject, checkpoint, away)
                    self.keep_question(subject, args[2], args[4], kw.get("bind"))
                return _hold(checkpoint, subject, held)
        self.reviewing = artifact
        writer = self.writer_of(author, artifact)
        draft = self.drafts.get(artifact.id) if artifact is not None else None
        task = self.review_task(checkpoint, subject, writer, [draft["base"]] if draft and draft["base"] else [])
        started = self.start(task)
        job = self.cast.context(self.ctx, writer, task=task)
        try:
            review = super().review(checkpoint, fn if started else _unavailable,
                                    *(job if isinstance(a, Context) else a for a in args), subject=subject,
                                    author=author, artifact=artifact, authors=[self.pair[writer]], **kw)
        except Exception as error:
            if started:
                self.cast.queue.fail(started, str(error)[:300], type(error).__name__)
            raise
        if started:
            self.close_review(started, review, subject, checkpoint)
        else:
            self.set_pending(subject, checkpoint, writer)
        if checkpoint == "C0" and review.decision == HOLD and review.evidence.get("critique_decision") == HOLD and any(
                f.owner in ("A1", author) for f in review.findings):  # the reviewer's own HOLD, no outage or guard
            self.event("C0", "hold", why=f"{subject}: its open points are A1's: a revision is asked for")
            return replace(review, decision=REVISE)
        if artifact is None or checkpoint not in ("C3", "C4"):
            return review
        if review.decision == PASS:
            review = self.accept_change(review, artifact, checkpoint)
        if review.decision == REVISE:
            vetoes[sha] = self.last_record
        if subject in self.pending:  # nominate()'s question: (problem, kit, parent, candidate, evidence, context)
            self.keep_question(subject, args[2], args[4], kw.get("bind"))
        return review

    def question(self, subject: str) -> Path:
        """Where a waiting nominee's comparison is kept: it names sealed cases, so with the evaluator's material."""
        return self.ctx.private_root / "a5_private" / "waiting" / f"{subject}.json"

    def keep_question(self, subject: str, parent: Candidate, evidence: dict, bind: dict | None) -> None:
        """What a C3 or C4 that waits for its reviewer is asked with, for this process or a later one."""
        evolve_store.write_json(self.question(subject), {"parent": parent.id, "evidence": evidence, "bind": bind})

    def ask_again(self, subject: str, checkpoint: str) -> None:
        """The waiting C3 or C4 of a nominee. A PASS counts only after accept_change ran the present checks."""
        try:
            asked, cand = json.loads(self.question(subject).read_text()), self.solution(subject)
            parent, evidence, bind = self.solution(asked["parent"]), asked["evidence"], asked["bind"]
        except (OSError, ValueError, KeyError, TypeError) as error:
            return self.withdraw(subject, f"its comparison cannot be read ({type(error).__name__}: {error})")
        review = self.review(checkpoint, a5.review_candidate, self.p, self.kit, parent, cand, evidence, self.ctx,
                             checkpoint=checkpoint, formulation=self.reviewed, cases=self.dev_cases(),
                             subject=subject, author=cand.origin, artifact=cand, **({"bind": bind} if bind else {}))
        if review.decision == PASS:
            self.add_nominee(cand, self.last_record, "its review was obtained later")
            with self.lock:
                self.pending.pop(subject, None)
            self.save()

    def reuse_review(self, checkpoint: str, previous: dict | None, report: Report, cand: Candidate, **kw):
        self.reviewing = cand
        return super().reuse_review(checkpoint, previous, report, cand, **kw)

    def enforce_blocking(self, review: Review, report: Report) -> Review:
        review, cand = super().enforce_blocking(review, report), self.reviewing
        if review.checkpoint == "C2" and review.decision == PASS:
            review = self.accept_change(review, cand, "C2")
        self.failure = (cand, review, report)
        return review

    @staticmethod
    def signature(report: Report | None, review: Review) -> tuple:
        """Only a solver's own confirmed failures repeat: a checker crash or a lost measurement is nobody's stall. A
        review that objects to a solver without a failing case repeats only when it says the same again."""
        if report is not None:
            report = Report([r for r in report.results if r.ok or r.status in tasks.SOLVER_FAILURES])
        return coordinator._Run.signature(report, review) or tuple(sorted(
            (f.owner, f.observation[:200]) for f in review.findings))

    def reviewers_back(self, *, wait: bool = False, only: str | None = None) -> bool:
        """What waits for a reviewer first, now that it is back: the formulation through C0, and no draft before it; a
        draft through the checkpoint it waits for, for the purpose it was written for; a nominee through its C3 or C4.
        True once a baseline is frozen. `wait`: until each reviewer is back or time is up. `only`: the drafts of that
        purpose."""
        rows = {s: r for s, r in self.pending.items() if r["checkpoint"] == "C0" or only in (None, r.get("purpose"))}
        if only and all(r["checkpoint"] == "C0" for r in rows.values()):
            return False
        for subject, row in sorted(rows.items(), key=lambda kv: kv[1]["checkpoint"] != "C0"):
            while wait and not self.cast.available(row["reviewer"]):
                self.pause(f"the review of {subject}")
            if not self.cast.available(row["reviewer"]):
                continue
            if row["checkpoint"] == "C0":
                if subject == f"formulation v{self.reviewed.version}":
                    self.ask_c0()
                else:
                    self.withdraw(subject, "a later version took its place")
                continue
            if self.c0_waits:
                return False
            purpose = row.get("purpose")
            if self.refused_formulation():
                self.withdraw(subject, self.refused_formulation())
            elif row["checkpoint"] not in ("C1", "C2"):
                line = self.lines.get(self.line_of(subject)) or {}
                if (line.get("nominee") or {}).get("variant") not in (None, "B"):  # add_nominee() takes no second one
                    self.withdraw(subject, "its line has its nominee")
                elif line and row.get("passed"):  # its C3 passed when it became part of another program
                    self.add_nominee(self.solution(subject), row["passed"], "its review was obtained later")
                    with self.lock:
                        self.pending.pop(subject, None)
                elif line and self.question(subject).is_file():
                    self.ask_again(subject, row["checkpoint"])
                else:  # no nominee, or one of a phase that was killed: it starts again
                    self.withdraw(subject, "it is not asked again")
            elif purpose == "alternative":
                cand = self.solution(subject)
                self.alternative(self.line_method(cand), start=cand, stage=row["checkpoint"])
            elif self.st.get("incumbent") and self.baseline_stands():
                self.withdraw(subject, "another baseline passed meanwhile")
            else:
                cand = self.solution(subject)
                if self.develop(self.line_method(cand), start=cand, stage=row["checkpoint"],
                                repair="its review was obtained later" if purpose == "repair" else None):
                    return True
            if self.pending.get(subject) is row:  # asked, and not waiting anew
                self.withdraw(subject, "its turn ended without a review")
        return False

    def withdraw(self, subject: str, why: str) -> None:
        with self.lock:
            self.pending.pop(subject, None)
        self.event("review", "withdrawn", why=f"{subject}: {why}")

    # --------------------------------------------------------------------------------- the inputs and the baseline

    def prepare_inputs(self) -> None:
        """The two verifiers and their kit, the two proposals and the one formulation, both sides' training cases."""
        if not self.resumed:
            self.recover()
        formulation = self.reviewed
        while True:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    model = pool.submit(self.propose) if formulation is None else None
                    try:
                        team_evidence.prepare(self)
                        team_evidence.training_cases(self)
                        out = (self.st.get("verifiers") or {}).get("out")
                        if out and self.held_verifiers():
                            raise SideOut(f"no sound verifier yet from {out}")
                    finally:  # what one half finished is not asked for again
                        formulation = model.result() if model else formulation
                break
            except Exception as error:
                if not _outage(error):
                    raise
                self.event("inputs", "provider out", why=f"{str(error)[:300]}: tried again")
                self.pause("the inputs", tasks.OUTAGE_S)
        if not self.gate_cases():
            self.choose_gate(self.train_cases())
        self.sync_required()
        self.coverage()
        if self.reviewed is None or self.c0_waits or self.refused_formulation():  # each phase asks once more
            self.set_reviewed(*self.c0(formulation))

    def recover(self) -> None:
        """Once per process. The work an earlier one left open is closed: the phase does it again from its records. Only
        a review that a recorded draft still waits for stays."""
        self.cast.resume(self.ctx.budget)
        waits = {f"review of {subject}" for subject in self.pending}
        while task := self.cast.queue.take(lambda t, _board: t.kind != tasks.REVIEW or t.expected not in waits):
            self.cast.queue.fail(task, "an earlier process left it", "interrupted")
        self.resumed = True

    def train_cases(self) -> list[Case]:
        return [Case.from_dict(c) for c in (self.st.get("cases") or {}).get(TRAIN, [])]

    def propose(self):
        """Two formulations written without sight of each other on one dossier, then one: a designated writer answers
        the other's proposal (C0 by the opposite side follows)."""
        from fora import research
        agenda = research.agenda(self.ctx.experience)
        self.ctx.save("research-plan.json", agenda)
        (self.ctx.run_dir / "research-plan.md").write_text(research.text(agenda) + "\n")
        dossier = None
        if self.ctx.settings.run.get("literature", False):
            dossier = self.write("literature", lambda job, _start: a1._dossier(self.p, job),
                                 side=self.choose("literature"), start=None, purpose="model", fixed=False)[0]

        def formulate(job, _start):
            if dossier is None:  # that stage gave none: not once more by each side, into one file
                job.settings.run = job.settings.run | {"literature": False}
            return a1.formulate(self.p, job)

        def one(side: str):
            return self.write("a1", formulate, side=side, start=None, purpose="model", fixed=True)[0]

        found, errors = {}, []
        with ThreadPoolExecutor(max_workers=len(config.SIDES)) as pool:
            for side, job in {s: pool.submit(self._retry, f"A1 ({s})", one, s) for s in config.SIDES}.items():
                try:
                    found[side] = job.result()
                    self.ctx.save(f"a1/proposal-{side}.json", found[side].to_dict())
                except Exception as error:  # noqa: BLE001 - one proposal is enough to go on
                    errors.append(error)
        if not found:
            raise errors[0]
        writer = self.choose("a1") if len(found) > 1 else next(iter(found))
        self.st["formulator"] = writer
        mine, other = found[writer], found.get(combined.opposite(writer))
        if other is None:
            self.event("A1", "one proposal", why=f"{type(errors[0]).__name__}: {str(errors[0])[:200]}")
            return mine
        ask = ("Another model formulated the same problem independently (below). Reconcile the two against the "
               "statement and the tiny examples: variables, constraints, objective direction, tolerances, decision "
               "encoding, recovery and the ranked methods. Resolve every disagreement. Derive the key bottleneck "
               "from the constraints. Preserve complementary mechanisms from both proposals in one scalable plan, "
               "including an inexpensive complete construction and a quality improvement phase. Keep at least one "
               "structurally different alternative. Give the invariant each relies on and an unseen regime that "
               "could disprove it. Examples diagnose errors, never define the target distribution.")
        if (self.ctx.experience or {}).get("informed"):
            ask += (" Explain in the proposed methods' experiments which past successes to retain, which failed "
                    "assumptions change and what previously untested mechanism to evaluate. Compare by mechanism.")
            if self.policy_.independent:
                ask += " Develop the implementation from scratch."
        review = Review("C0", REVISE, f"formulation v{mine.version}",
                        findings=[Finding(observation=ask, owner="A1", severity="major")],
                        feedback={"A1": f"{ask}\n\n# The other proposal\n{other.text()}"})
        try:
            merged = self.revise(mine, review)
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001 - C0 still judges the writer's own proposal
            self.event("A1", "reconcile failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return mine
        self.event("A1", "reconciled",
                   why=f"two proposals into formulation v{merged.version} by {self.st['formulator']}")
        return merged

    def fresh_build_boundary(self, before: str) -> None:
        """No line of its own waits behind the build here."""

    def held_verifiers(self) -> str | None:
        """Why nothing can be decided now: too few sound verifiers (A5's defect, never a solver's failure)."""
        return "; ".join(team_evidence.holds(Path(self.ctx.run_dir).parent, self.p)) or None

    def history_start(self) -> None:
        """In discovery the authors inherit experiment summaries only. Measurements stay local to the run."""
        notes = self.ctx.experience or {}
        self.st.setdefault("paired", {}).update(independent=self.policy_.independent,
                                                informed=bool(notes.get("informed")), prior_runs=notes.get("runs", []))
        if notes:
            self.ctx.save("experience.json", notes)
            text = experience.brief(notes, full=True) or "No prior experimental findings for this problem version."
            (self.ctx.run_dir / "experience.md").write_text(text + "\n")
        if not self.policy_.independent:
            super().history_start()

    def build_baseline(self) -> None:
        """Resume this team's work or build from C0. Only inheritance mode may adopt an older solver."""
        held = self.held_verifiers()
        if held:
            return self.unresolved(f"held: {held}")
        if self.st.get("incumbent") or (not self.policy_.independent and self.adopt_incumbent()) or self.reviewers_back():
            return
        if self.refused_formulation():
            return self.unresolved(f"held: {self.refused_formulation()}")
        super().build_baseline()
        while not self.st.get("incumbent") and self.pending:
            if self.reviewers_back(wait=True):
                return

    def next_method(self, tried: list[str]):
        """The next ranked method. Beside a baseline, whose method may come from another run's list: never one of its
        name, and one of another family first."""
        if self.stage == "baseline" and self.pending and self.reviewers_back():
            return None
        if self.refused_formulation():
            return None
        base = self.st.get("baseline")
        notes = self.ctx.experience
        if base is None:
            if not tried and self.reviewed and (notes or {}).get("informed"):
                return min(self.reviewed.methods, key=lambda m: (experience.priority(notes, m, explore=False), m.rank),
                           default=None)
            if self.policy_.independent and tried and self.reviewed:
                used = set().union(*(self.families(name) for name in tried))
                left = [m for m in self.reviewed.methods if m.name not in tried]
                return min(left, key=lambda m: (not (_parts(m.family) - used),
                                                experience.priority(notes, m, explore=True), m.rank), default=None)
            return super().next_method(tried)
        known = self.families(base["method"])
        left = [m for m in self.reviewed.methods if m.name not in {*tried, base["method"]}]
        return min(left, key=lambda m: (bool(_parts(m.family) & known),
                                        experience.priority(notes, m, explore=True), m.rank), default=None)

    def families(self, method: str) -> set[str]:
        """The strategy families of a method by name: of the formulation in force, else of the pinned incumbent's."""
        lists = [self.reviewed.methods]
        if not self.policy_.independent:
            try:
                lists.append(Formulation.from_dict(json.loads(Path(self.pin["formulation"]).read_text())).methods)
            except (OSError, ValueError, KeyError, TypeError):
                pass  # not recorded
        return next((_parts(m.family) for methods in lists for m in methods if m.name == method), set())

    def adopt_incumbent(self) -> bool:
        """The pinned incumbent's editable copy as the baseline. Its approval stands, so a copy that passes every
        current check needs no new review; any other goes through C2 and its repairs. The pinned bytes stay the
        control."""
        sha = self.pin.get("sha256")
        if not sha or not self.pin.get("editable") or not self.pin_eligible():
            return False
        cand = self.paired_parents()["incumbent"].get("parent")
        if cand is None or not self.rooted(sha, cand):
            return False
        self.store(cand)
        cases = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress, *self.gate_cases()]
        self.need("the incumbent's checks", self.estimate(cases))
        report = team_evidence.measured(self, cand, cases, "incumbent-check")
        _evidence, problem = self.verified(cand)
        infeasible = {c.name for c in cases if (c.expected or {}).get("feasible") is False}
        advice = {c.name for c in cases if feasibility.advisory(c)}
        failing = sorted(r.case for r in report.results if not r.ok and r.case not in infeasible | advice)
        if problem is None and not failing:
            self.last_record = ""
            self.freeze(cand, Review("C2", PASS, cand.id), why=f"the pinned incumbent {sha[:12]} passes every current "
                                                               "check")
            self.release(grace=False)
            return True
        self.event("baseline", "the incumbent's copy fails current checks", why=f"{cand.id}: "
                   f"{len(failing)} case(s) not passed: C2 judges it")
        return not self.refused_formulation() and self.develop(self.line_method(cand), start=cand)

    def freeze(self, cand: Candidate, review: Review, why: str | None = None) -> None:
        """The working baseline is an accepted program. A different method's is kept apart (alternative)."""
        if not self.covered(self.base_sha(cand)):
            raise changes.Refused(f"{cand.id} is no accepted program: it cannot be the baseline")
        if self.pool_name == "alternative":
            self.verified_alternative = self.entry(cand, verified=True, released=False, checkpoint="C2",
                                                   review_record=self.last_record, why="C2 PASS: a different method")
            return self.event("C2", "alternative verified", why=f"{cand.id} ({cand.method})")
        super().freeze(cand, review, why)
        self.cast.pools.baseline(True, f"{cand.id} is frozen")

    def ensure_solver(self) -> None:
        """No fallback here: the final step's guaranteed chain ranks the team's programs on its own fresh suites and
        reserve. The next phase still builds a missing baseline."""

    def dev_deadline(self) -> None:
        """The absolute launch clock protects a second wave even when the first construction keeps failing."""
        if self.full is not None:
            end = self.full - self.reserve
            if self.st.get("phase") == "baseline":
                grant = evolve_store.read_json(self.ctx.run_dir.parent / "budget.json", {}) or {}
                window = float(grant.get("tracks_window_s") or 0)
                protected = window * (1.0 - self.policy_.baseline_fraction)
                end -= protected
                self.st.setdefault("paired", {}).update(baseline_deadline=end, improve_reserved_s=round(protected, 2))
            self.ctx.budget.deadline = end

    def generator_code(self) -> str | None:
        first = super().generator_code()
        if first:
            return first
        other = self.ctx.run_dir / "cases" / config.SIDES[1] / "train/generator.py"
        return other.read_text() if other.is_file() else None

    def repair_seed(self):
        """A runnable current draft with disclosed failures, for its own writer only. Never an accepted parent."""
        if self.pending or self.c0_waits or self.refused_formulation() or self.held_verifiers():
            return None
        by_name = {m.name: m for m in self.reviewed.methods}
        candidates = []
        for entry in lessons.entries(self.ctx.run_dir, earlier=False):
            cid = entry.get("candidate")
            draft = self.drafts.get(cid)
            if (not draft or not self.cast.available(draft["writer"]) or entry.get("stage") not in ("C1", "C2")
                    or entry.get("decision") != REVISE or not entry.get("failures") or type(entry.get("cases")) is not int
                    or entry.get("method") not in by_name or entry.get("key_id") != registry.key_id(self.key)
                    or entry.get("formulation", self.reviewed.version) != self.reviewed.version
                    or type(entry.get("failed")) is not int or not 0 < entry["failed"] <= entry["cases"]):
                continue
            try:
                cand = self.solution(cid)
            except (OSError, ValueError, KeyError):
                continue
            if (cand.method != entry.get("method") or cand.formulation_version not in (None, 0, self.reviewed.version)
                    or self.base_sha(cand) != entry.get("sha256")
                    or "# EVOLVE-BLOCK-START" not in cand.solver or self.covered(entry["sha256"])):
                continue
            fraction = entry["failed"] / entry["cases"]
            candidates.append(((fraction, -entry["cases"], -entry.get("time", 0)), cand, draft["writer"]))
        if candidates:
            _, cand, side = min(candidates, key=lambda row: row[0])
            return cand, side, by_name[cand.method]

    def repair_search(self) -> None:
        """One bounded A3 feasibility search. The same writer retains its draft, followed by full C1 and C2."""
        budget = self.ctx.budget
        if not self.policy_.iterative_search or self.st.get("recovery_search") or not budget.left("a3"):
            return
        choice = self.repair_seed()
        if not choice:
            return
        seed, side, method = choice
        dev = [c for c in self.dev_cases() if (c.expected or {}).get("feasible") is not False]
        if not dev:
            return
        remaining = budget.remaining_s()
        # Leave two full checks and review time in the team window, apart from the separately reserved final step.
        checks = 2 * self.estimate([*dev, *self.kit.stress]) + 120
        seconds = min(0.45 * remaining, remaining - checks)
        if seconds < coordinator.SEARCH_MIN_S:
            return
        seconds = min(seconds, 3600)
        trials = min(self.policy_.recovery_trials, budget.left("a3"))
        record = self.st["recovery_search"] = {"seed": seed.id, "writer": side, "trials": trials,
                                              "window_s": round(seconds, 1), "result": "started"}
        self.event("A3", "feasibility search", why=f"{seed.id} by {side}, up to {trials} trials")

        def run(job, start):
            job.budget.deadline = min(time.time() + seconds, job.budget.deadline or float("inf"))
            return a3.evolve(self.p, start, self.reviewed, dev, {}, job, out_dir=self.ctx.run_dir / "evolution/recovery",
                             iterations=trials, top=1, feasibility=True)

        try:
            found, _ = self.write("a3", run, side=side, start=seed, purpose="search", fixed=True)
        except (BudgetExceeded, llm.LLMError) as error:
            record["result"] = str(error)[:180]
            return
        if not found:
            record["result"] = "no measured improvement"
            return
        record.update(candidate=found[0].id, result="recheck")
        passed = self.develop(method, start=found[0], stage="C1")
        record["result"] = "verified" if passed else "unverified"

    # Recorded seeds

    def rooted(self, sha: str, cand: Candidate) -> bool:
        """Whether a recorded solver may start the team's work: accepted already, released with an approval, or its
        complete program reviewed now by a family outside its authors (by both when both wrote it)."""
        if self.covered(sha):
            self.adopt_loader(sha, cand)
            return True
        try:
            self.ledger.root(self.ctx.settings, self.key, sha)
        except changes.Damaged:
            raise
        except changes.Refused:
            reviews = self.seed_reviews(sha)
            try:
                if not reviews:
                    raise changes.Refused("no reviewer approved its complete program")
                self.ledger.root(self.ctx.settings, self.key, sha, reviews=reviews)
            except changes.Damaged:
                raise
            except changes.Refused as error:
                self.st.setdefault("refused_seeds", []).append(sha)
                self.event("change", "seed refused", why=f"{sha[:12]}: {str(error)[:300]}")
                return False
        self.event("change", "root", why=f"{cand.id}: the recorded solver {sha[:12]}")
        self.adopt_loader(sha, cand)
        return True

    def adopt_loader(self, sha: str, cand: Candidate) -> None:
        """Work goes on with the editable copy under the present loader, an accepted step of its own; a recorded solver
        that differs in more is measured, and changed, as its exact bytes."""
        if self.sha_of(cand) != sha and not self.covered(self.sha_of(cand)):
            try:
                self.ledger.recompose(sha, cand)
            except changes.Damaged:
                raise
            except changes.Refused:
                self.st.setdefault("roots", {})[cand.id] = sha
                return
        self.exact.pop(cand.id, None)
        self.st.get("exact_bytes", {}).pop(cand.id, None)
        self.store(cand)

    def seed_reviews(self, sha: str) -> list[Review]:
        authors = coordinator.recorded_authors(self.ctx.settings, self.key, sha)["models"]
        families = {config.family(m) for m in authors}
        outside = [s for s in config.SIDES if config.family(self.pair[s]) not in families]
        out = []
        for side in (outside[:1] or config.SIDES) if authors else ():
            writer = combined.opposite(side)
            task = self.review_task("seed", f"{sha[:12]} by {side}", writer, [])
            while True:  # without this reviewer nothing the other side writes can be accepted either: wait for it
                while self.start(task) is None:
                    self.pause(f"the review of seed {sha[:12]}")
                job = self.cast.context(self.ctx, writer, task=task)
                try:
                    review = changes.review_seed(self, self.key, sha, side=side, ctx=job, formulation=self.reviewed)
                except Exception as error:
                    self.cast.queue.fail(task, str(error)[:300], type(error).__name__)
                    raise
                if review.decision != HOLD or self.cast.available(side):
                    break
                self.cast.queue.release(task, "the reviewer's provider is out")
            self.cast.queue.commit(task, result={"decision": review.decision}, parents=(),
                                   required_version=task.required_version)
            if review.decision != PASS:
                return []
            out.append(review)
        return out

    def seed_permission(self, sha: str) -> tuple[bool, str]:
        """Either family's recorded solver may seed the team, whose ledger names its authors; unknown ones never."""
        if self.policy_.independent:
            return False, "independent discovery uses earlier solvers only as controls"
        if sha in self.st.get("refused_seeds", []):
            return False, "its complete program was not approved as a root"
        try:
            known = coordinator.recorded_authors(self.ctx.settings, self.key, sha)["models"]
        except Exception as error:  # noqa: BLE001
            return False, f"its authorship cannot be read ({type(error).__name__})"
        return (True, "") if known else (False, "its authorship is unknown: never a root of the team's work")

    def seed_records(self, used: set[str]) -> tuple[list[dict], list[dict]]:
        if self.policy_.independent:
            return [], []
        return super().seed_records(used)

    def try_feasibility_line(self, when: str) -> bool:
        """Give A1 one opportunity to rethink a shared design failure before spending more calls repairing it."""
        if self.policy_.independent and not self.st.get("strategy_reconsidered") and not self.pending and \
                self.reviewed and not self.st.get("incumbent"):
            trigger = self.feasibility_trigger()
            if trigger and trigger.get("shared_methods") and self.reconsider_strategy():
                return False  # the baseline loop will pick from the newly approved strategy
        return super().try_feasibility_line(when)

    def reconsider_strategy(self) -> bool:
        budget = self.ctx.budget
        if budget.remaining_s() < 180 or budget.left("a1") < 2 or budget.left("a5") < 2 or budget.left("a2") < 1:
            return False
        before = self.reviewed
        self.st["strategy_reconsidered"] = {"from": before.version, "accepted": False}
        request = ("Different designs failed the same feasibility requirement. Revisit the literature and derive "
                   "the shared structural cause. Keep the mathematical requirements fixed. Add a distinctly named, "
                   "top-ranked method with a different representation, construction or decomposition that removes "
                   "the cause. Explain why it scales, the recovery invariant, and how to test objective quality "
                   "on unseen distributions. Changing thresholds or patching individual inputs is insufficient.")
        review = Review("C0", REVISE, f"formulation v{before.version}",
                        findings=[Finding(observation=request, owner="A1", severity="major")])
        self.event("A1", "reconsider strategy", why="different methods share a blocking failure")
        try:
            revised = self.revise(before, review)
        except BudgetExceeded:
            if budget.remaining_s() <= 0:
                raise
            return False
        except Exception as error:  # a failed optional revision leaves the last approved strategy in force
            self.event("A1", "strategy revision failed", why=type(error).__name__)
            return False
        existing = {m.name for m in before.methods} | set(self.st["methods"]["tried"])
        if not {m.name for m in revised.methods} - existing:
            return False
        checked, verdict = self.c0(revised)
        self.set_reviewed(checked, verdict)
        accepted = verdict.decision == PASS and self.reviewed.version > before.version and any(
            m.name not in existing for m in self.reviewed.methods)
        self.st["strategy_reconsidered"].update(accepted=accepted, version=self.reviewed.version)
        return accepted

    def feasibility_trigger(self) -> dict | None:
        """Discovery can recover its own candidates after distinct designs fail, without consulting the registry."""
        if self.policy_.independent:
            if not self._flag("feasibility", True) or self.kit is None or self.reviewed is None or \
                    len(self.st.get("feasibility_lines") or []) >= self._setting("lines", 2) or \
                    len(self.st["methods"]["tried"]) < min(2, len(self.reviewed.methods)):
                return None
            failed = lessons.defeats(lessons.entries(self.ctx.run_dir, earlier=False))
            threshold = max(1, self._setting("defeated_by", 2))
            repeated = {}
            shared = False
            for case in self.kit.regression:
                row = failed.get(self._input(case.path)[0])
                if row and len(row["hashes"]) >= threshold:
                    repeated[case.name] = len(row["hashes"])
                    shared |= len(row["methods"]) >= 2
            if not repeated:
                return None
            return {"cases": sorted(repeated), "defeated_by": repeated, "shared_methods": shared, "sources": ["current run"],
                    "why": "repeated blocking failures during independent discovery"}
        found = super().feasibility_trigger()
        if found or self.kit is None or self.reviewed is None or self.st.get("feasibility_lines") \
                or not self._flag("feasibility", True) or self.pool_name != "build":
            return found
        try:
            settings = self.ctx.settings
            if registry.view(settings, self.key)["incumbent"] or not registry.records(settings, self.key):
                return None
        except Exception:  # noqa: BLE001 - an unreadable registry offers no seed
            return None
        return {"cases": [], "defeated_by": {}, "sources": ["registry"],
                "why": "no eligible incumbent, and the registry holds a solver to repair"}

    def feasibility_seed(self, trigger: dict, line: int) -> dict | None:
        for _ in range(SEED_TRIES):
            seed = super().feasibility_seed(trigger, line)
            if seed is None:
                return None
            self.store(seed["cand"])
            if seed["cand"].id in self.drafts or self.rooted(seed["sha256"], seed["cand"]):
                return seed
            self.exact.pop(seed["cand"].id, None)
        return None

    def line_measure(self, cand: Candidate, cases: list[Case], label: str) -> Report:
        report = super().line_measure(cand, cases, label)
        self.line_reports[cand.id] = report
        return report

    def feasibility_repair(self, cand, report, failing, seed, *, attempts=(), attribution=None) -> Candidate | None:
        """One attempt of the repair line; a stall (fora.tasks.stall) moves it to the other writer, then ends it."""
        done = [tasks.Attempt(self.drafts[a["candidate"]]["writer"], self.stage, frozenset(
            (r.case, r.status) for r in self.line_reports[a["candidate"]].results if r.measured and not r.ok),
            bool(a.get("kept"))) for a in attempts
            if a.get("candidate") in self.drafts and a["candidate"] in self.line_reports]
        found = tasks.stall(done, self.policy_.stall_repeats)
        if found is not None:
            self.event("repair", "stalled",
                       why=f"{found.failure[0]} ({found.failure[1]}) again: another {found.switch}")
            if found.switch == "strategy":
                return None
        with self.avoiding(found.avoid if found else self.avoid):
            return super().feasibility_repair(cand, report, failing, seed, attempts=attempts, attribution=attribution)

    def attribute(self, incumbent: Candidate, failing: list[Case]) -> tuple[str, Candidate]:
        """A repair starts from an accepted program only: an ablated one that nobody accepted just informs it."""
        owner, start = super().attribute(incumbent, failing)
        return (owner, start) if self.covered(self.base_sha(start)) else ("A1/A2", incumbent)

    # ------------------------------------------------------------------------------------------------ improvement

    @property
    def improvable(self) -> bool:
        return True  # a baseline that the first phase did not reach is built first

    def _paired_body(self) -> None:
        """Probe the baseline and clear its blockers, then the search phases, each from the strongest accepted solver;
        try one alternative on a stall or to cover an unexplored family, then measure the portfolio."""
        rec = self.st.setdefault("paired", {})
        rec.update({"experiment": (self.pin.get("experiment") or {}).get("id"), "started": coordinator._now(),
                    "pin": {k: self.pin.get(k) for k in ("sha256", "editable", "loader", "qualified", "version")}})
        self.lines = self.load_lines()
        self.need("team development", 60)
        self.prepare_inputs()
        if not self.st.get("incumbent"):
            self.repair_search()
        if not self.st.get("incumbent"):
            self.build_baseline()
        if not self.st.get("incumbent"):
            return self.unresolved("no verified baseline to improve")
        held = self.held_verifiers() or self.refused_formulation()
        if held:
            return self.unresolved(f"held: {held}")
        self.defend()
        done = sum(1 for line in self.lines.values() if line.get("finished"))
        for k in range(done, self.policy_.search_phases):
            self.reviewers_back()
            if self.strongest() is None:  # nothing passes: a different method before any search
                self.different_method()
            parent = self.strongest() or self.defeated_start()
            if k and self.policy_.iterative_search:
                # Rotate to an independently constructed and approved alternative after a stalled phase.
                used = {e["parent"].id for e in self.lines.values() if e.get("parent")}
                alternative = next((e for e in self.entries() if e.get("line") == "fresh"
                                    and e["id"] not in used and self.required_list.complete(e["sha256"])), None)
                if alternative and parent and parent.id in used:
                    parent = self.candidate(alternative)
            if parent is None:
                self.unresolved("no accepted program to search from: no search starts")
                break
            improved = self.search_phase(k, parent)
            if self.out_of_time():
                break
            if not improved:
                self.different_method()
        # A successful search can otherwise spend every run on the same idea. Use only the existing
        # alternative allowance and leave the baseline, search phases and final comparison reserve intact.
        notes = self.ctx.experience or {}
        if (notes.get("runs") and notes.get("unexplored") and "fresh" not in self.lines and not self.pending
                and not self.out_of_time() and self.cast.pools.left("alternative") > 0):
            alternative = self.next_method(self.st["methods"]["tried"])
            if (alternative and experience.unexplored(notes, alternative)
                    and not _parts(alternative.family) & self.families(self.st["baseline"]["method"])):
                self.different_method(reason="no prior build in this family")
        if self.pending:
            while self.pending and not self.out_of_time():
                self.reviewers_back(wait=True)
            self.defend()
        self.measure_portfolio()

    def defeated_start(self) -> Candidate | None:
        """Where a search starts when nothing passes the required list: the accepted working baseline. It stays out of
        the shortlist (entries()); a variant that passes the whole list may enter it. None without an accepted one."""
        base = self.candidate(self.st["baseline"])
        sha = self.base_sha(base)
        if not self.covered(sha):
            return None
        self.event("required", "search from a defeated baseline", why=f"{base.id} fails "
                   f"{sorted(self.required_list.failed(sha))[:4]}; only a variant that passes the list can be nominated")
        return base

    def baseline_stands(self) -> bool:
        """Whether the working baseline passed every case of the present required list."""
        return self.required_list.complete(self.base_sha(self.candidate(self.st["baseline"])))

    def load_lines(self) -> dict:
        """The portfolio's lines as an earlier process recorded them."""
        out = {}
        for tag, row in ((self.st.get("paired") or {}).get("lines") or {}).items():
            out[tag] = dict(row) | {"parent": self.candidate(row["parent"]) if row.get("parent") else None}
        return out

    def defend(self) -> None:
        """Both generators against the baseline, then every nominee; then the baseline, every nominee and the control on
        what the required list gained. A defeated baseline is repaired and probed once more; while none passes, only a
        nominee that does can be a parent (strongest). A probe that did not finish shows nothing and is tried again at
        the next defence."""
        for _ in range(2):
            self.sync_required()
            base = self.candidate(self.st["baseline"])
            until = None if self.ctx.budget.deadline is None else \
                time.time() + self.ctx.budget.remaining_s() / PROBE_SHARE
            probed = team_evidence.probe(self, {"B": base} | self.nominees(), required=self.required_list, until=until)
            if probed.get("incomplete"):
                self.event("required", "probes missing", why=f"{probed['incomplete'][:4]}")
            found = team_evidence.recheck(self, self.required_list, {"B": base} | self.nominees())
            self.check_incumbent_line({"parent": None, "why": ""})  # the control, on the same cases
            for label, row in found.items():
                if row["failed"] and label != "B":
                    self.event("required", "candidate defeated", why=f"{label}: {sorted(row['failed'])[:6]}")
            if not found["B"]["failed"]:
                if not found["B"]["complete"]:
                    self.event("required", "baseline not measured", why=f"{found['B']['unmeasured'][:6]}: held")
                return
            self.cast.pools.baseline(False, f"{base.id} fails {sorted(found['B']['failed'])[:4]}")
            self.repairing = True
            try:
                if self.repair_failures(base).id == base.id and not self.reviewers_back(wait=True, only="repair"):
                    return
            finally:
                self.repairing = False

    def nominees(self) -> dict[str, Candidate]:
        return {e["id"]: self.candidate(e) for e in self.entries()}

    def entries(self) -> list[dict]:
        """The portfolio's nominees that still stand: accepted changes, no confirmed failure on the required list.
        Newly made variants before unchanged starting points, one per program."""
        rows = [line["nominee"] for line in self.lines.values() if line.get("nominee")]
        out = {}
        for entry in sorted(rows, key=lambda e: e.get("variant") == "B"):
            if entry["sha256"] not in out and self.covered(entry["sha256"]) \
                    and not self.required_list.failed(entry["sha256"]):
                out[entry["sha256"]] = entry
        return list(out.values())

    def strongest(self) -> Candidate | None:
        """Where the next phase starts: the best accepted program by development gain, whoever wrote it. It passed the
        present required list; None when nothing did."""
        best = max((e for e in self.entries() if self.required_list.complete(e["sha256"])),
                   key=lambda e: (e.get("development") or {}).get("gain") or 0.0, default=None)
        stands = self.baseline_stands()
        if best is not None and (not stands
                                 or ((best.get("development") or {}).get("gain") or 0.0) > self.policy.min_gain):
            return self.candidate(best)
        return self.candidate(self.st["baseline"]) if stands else None

    def search_phase(self, k: int, parent: Candidate) -> bool:
        """One bounded phase from `parent`: A3 and A4 on opposite sides, then the inherited development comparison. The
        roles' sides swap from phase to phase (Cast.writer), so either model goes on from the other's accepted work.
        A phase that an earlier process left unfinished starts again with its sides. True when it nominated something
        better than its parent."""
        before = next((line["sides"] for tag, line in self.lines.items()
                       if tag.startswith(f"search-{k + 1}-") and not line.get("finished")), None)
        evolver = self.choose("a3", prefer=before["a3"] if before else None)
        self.sides = {"a3": evolver, "a4": self.choose("a4", prefer=combined.opposite(evolver))}
        self.mathematics = []
        tag = self.stage = f"search-{k + 1}-{evolver}"
        if before and before["a3"] != evolver:
            del self.lines[f"search-{k + 1}-{before['a3']}"]
        known = [e for e in (self.st["baseline"], *(line.get("nominee") for line in self.lines.values()))
                 if e and e["id"] == parent.id and e.get("review_record")]
        line = {"tag": tag, "parent": parent, "sides": dict(self.sides), "why": f"from {parent.id}",
                "review_record": known[0]["review_record"] if known else None}
        self.lines[tag] = line
        self.st["paired"]["active"] = [tag]
        try:
            with self.phase_calls(self.policy_.search_phases - k):
                self.develop_line(tag, line)
        except BudgetExceeded as error:
            line["stopped"] = str(error)[:300]
            self.event("paired", "line stopped", why=f"{tag}: {error}")
        line["finished"] = True
        self.record_lines(self.lines)
        if not self.out_of_time():
            self.defend()
            self.measure_portfolio()
        found = line.get("nominee")
        return bool(found and found["id"] != parent.id and found in self.entries())

    @contextmanager
    def phase_calls(self, phases: int):
        """The phase's share of A3's and A4's remaining calls; what it leaves goes to the later phases."""
        budget, before = self.ctx.budget, {}
        for role in ("a3", "a4"):
            total, used = budget.calls.get(role), budget.used.get(role, 0)
            if total is not None:
                before[role] = (total, used + -(-max(0, total - used) // phases))
                budget.calls[role] = before[role][1]
        try:
            yield
        finally:
            for role, (total, share) in before.items():  # A4's calls moved to A3 (no path for A4) stay moved
                budget.calls[role] = total + budget.calls[role] - share

    def line_window(self, tag: str, dev: list[Case], reserve: float, later: list[str]) -> dict:
        """The inherited window, shared evenly with the phases still to come and their comparisons, never below the
        protected search time when that fits."""
        plan = super().line_window(tag, dev, reserve, later)
        left = self.policy_.search_phases - int(tag.split("-")[1])
        if plan.get("window_s") is not None and left > 0:
            whole = plan["window_s"] - left * (reserve + self.estimate(dev))
            plan["window_s"] = min(plan["window_s"], max(plan["search_min_s"], whole / (left + 1)))
        return plan

    def ablation_plan(self, tag: str | None) -> dict:
        """The launch plan reserves ablations by its own lines; the phases use them in that order."""
        lines = list(self.planned_work.get("lines") or {})
        if tag and tag.startswith("search-") and lines:
            tag = lines[min(int(tag.split("-")[1]), len(lines)) - 1]
        return super().ablation_plan(tag)

    def decomposition_blockers(self, cand: Candidate, decomposition: dict | None) -> list[str]:
        """An accepted program's decomposition was approved when it was accepted."""
        return [] if self.covered(self.sha_of(cand)) else \
            coordinator._Run.decomposition_blockers(cand, decomposition)

    def different_method(self, *, reason: str = "nothing better was found") -> None:
        """The next ranked method as one more member of the portfolio, once per run."""
        if "fresh" in self.lines:
            return
        method = self.next_method(self.st["methods"]["tried"])
        self.lines["fresh"] = {"tag": "fresh", "parent": None, "why": "no other method"}
        if method is not None and self.cast.pools.left("alternative") > 0:
            self.st["methods"]["tried"].append(method.name)
            used = self.st["baseline"]["method"]
            known = ", ".join(sorted(self.families(used))) or "family not recorded"
            self.event("method", "alternative", why=f"{method.name} ({method.family}) beside {used} ({known}): {reason}")
            self.alternative(method)
        self.record_lines(self.lines)

    def alternative(self, method, *, start: Candidate | None = None, stage: str = "C2") -> None:
        """`method` from the same formulation, built without sight of any solver, or its draft `start` whose reviewer is
        back. The working baseline stays, unless it no longer passes the required list."""
        line = self.lines.setdefault("fresh", {"tag": "fresh", "parent": None})
        line["why"] = f"{method.name}: not verified at C2"
        before, self.verified_alternative = self.stage, None
        self.stage, self.pool_name = f"alternative-{method.name}"[:60], "alternative"
        try:
            self.need("a different method", 2 * self.estimate(self.dev_cases()))
            self.develop(method, start=start, stage=stage)
        except BudgetExceeded as error:
            line["why"] = str(error)[:300]
        finally:
            self.stage, self.pool_name = before, "build"
        made = self.verified_alternative
        if made is None:
            return self.record_lines(self.lines)
        line.update(why=method.name, nominee=self.nominee_entry(
            "fresh", "Fresh", self.candidate(made), made["review_record"], development=None,
            why=f"a different method ({method.name}); A5 C2 PASS"))
        self.record_lines(self.lines)
        if not self.baseline_stands():
            self.st["baseline"] = self.st["incumbent"] = made
            self.cast.pools.baseline(True, f"{made['id']} ({method.name}) takes the defeated baseline's place")
        if not self.out_of_time():
            self.defend()
            self.measure_portfolio()

    def line_of(self, candidate_id: str) -> str | None:
        """The line whose comparison measured this candidate."""
        return next((t for t, line in self.lines.items() for v in line.get("variants") or []
                     if v.get("candidate") == candidate_id), None)

    def add_nominee(self, cand: Candidate, record: str, why: str) -> None:
        """A candidate whose review came after its phase had closed."""
        tag = self.line_of(cand.id)
        if tag is None or (self.lines[tag].get("nominee") or {}).get("variant") not in (None, "B"):
            return
        variant = next(v["variant"] for v in self.lines[tag]["variants"] if v.get("candidate") == cand.id)
        if variant == "HR":
            return  # its evidence was frozen without it
        found = self.lines[tag].get("decomposition") or {}
        self.lines[tag]["nominee"] = self.nominee_entry(
            tag, variant, cand, record, development=None, why=why,
            module=f"research/{tag}" if cand.strengthening else None,
            **({"decomposition": found["record"]} if variant == "R" and found.get("record") else {}))
        self.record_lines(self.lines)

    def measure_portfolio(self) -> None:
        """Every nominee and the baseline on the same development cases, so that their gains compare. A screen only."""
        entries, dev = self.entries(), self.dev_cases()
        if not entries:
            return
        try:
            self.need("the portfolio's comparison", self.expect(dev))
            names = {c.name for c in dev if c.kind in (PUBLIC, TRAIN)}
            base = team_evidence.measured(self, self.candidate(self.st["baseline"]), dev, "portfolio")
            refs = base.objectives()
            floor = self.dev_score(base, refs, names)
            for entry in entries:
                self.need("the portfolio's comparison", self.expect(dev))
                report = team_evidence.measured(self, self.candidate(entry), dev, "portfolio")
                score = self.dev_score(report, refs, names)
                entry["development"] = (entry.get("development") or {}) | {
                    "score": score, "parent_score": floor, "gain": round(score - floor, 6), "against": "baseline"}
        except BudgetExceeded as error:
            self.event("paired", "portfolio not measured again", why=str(error)[:300])
        self.record_lines(self.lines)

    def close_track(self) -> None:
        """The frozen shortlist: at most [combined] nominees distinct programs, each accepted change by change and none
        failing the present required list. A case that came too late to be measured here is named ("unmeasured"): it is
        a gate of the final comparison. Each has its review status and its changes. The unchanged control is the
        final step's own."""
        rec = self.st.setdefault("paired", {})
        self.lines = self.lines or self.load_lines()
        if self.kit is not None and self.st.get("baseline"):  # what the last reviews found counts too
            try:
                self.sync_required()
                team_evidence.recheck(self, self.required_list,
                                      {"B": self.candidate(self.st["baseline"])} | self.nominees())
            except BudgetExceeded as error:
                self.event("required", "last recheck stopped", why=str(error)[:300])
        if self.st.get("baseline") and self.st["baseline"].get("review_record"):
            base = self.candidate(self.st["baseline"])
            if self.sha_of(base) != self.pin.get("sha256"):
                self.lines.setdefault("baseline", {"tag": "baseline", "parent": base, "why": "the working baseline",
                                                   "nominee": self.nominee_entry(
                                                       "baseline", "B", base, self.st["baseline"]["review_record"],
                                                       development=None, why="the working baseline")})
        nominees, left_out = [], []
        settings, control = self.ctx.settings, self.pin.get("sha256") if self.pin_eligible() else None
        covers = {e["sha256"]: self.ledger.coverage(e["sha256"]) for e in self.entries()}
        # one that no approval can make the incumbent never takes the place of one that can win
        barred = {sha for sha, c in covers.items()
                  if changes.displaces(settings, self.key, changes.attainable(settings, c), control)}
        for entry in sorted(self.entries(), key=lambda e: (e["sha256"] in barred,
                                                           not self.required_list.complete(e["sha256"]),
                                                           -((e.get("development") or {}).get("gain") or 0.0))):
            cover = covers[entry["sha256"]]
            if entry["sha256"] == self.pin.get("sha256"):
                continue
            if len(nominees) >= self.policy_.nominees:
                left_out.append(f"{entry['id']}: beyond the {self.policy_.nominees} nominees")
            else:
                done = self.st.get("probes") or {}
                nominees.append(entry | {"unprobed": [s for s in config.SIDES if f"{entry['sha256']}:{s}" not in done],
                                         "review_status": changes.attainable(self.ctx.settings, cover),
                                         "changes": cover.summary(),
                                         "unmeasured": [c.name for c in self.required_list.missing(entry["sha256"])],
                                         "required_version": self.required_list.version})
        self.record_lines(self.lines)
        rec.update(nominees=nominees, left_out=left_out, closed=coordinator._now(),
                   required_digest=self.required_list.digest,  # the final step holds on any other list
                   calls_used=dict(self.ctx.budget.used), calls_declared=dict(self.ctx.budget.calls),
                   pools=self.cast.pools.summary(), accounting=tasks.accounting(self.ctx.run_dir, self.ctx.settings))
        self.event("paired", "track closed", why=f"{len(nominees)} nominee(s): " + ", ".join(
            f"{n['line']}/{n['variant']} {n['id']} ({n['review_status']})" for n in nominees)
            + (f"; left out: {left_out}" if left_out else ""))
