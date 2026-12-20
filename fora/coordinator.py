"""Coordinator (architecture sections 1, 2, 7, 8): schedules the agents, manages retries and budgets,
preserves the best verified solver (the incumbent) and records every decision. Owner: COORD agent.

Run as `starter/.venv/bin/python -m fora.coordinator <slug> --phase baseline|improve [--run-id ID]
[--data DIR] [--python ALGO_PY] [--set section.key=value ...]`.
State persists in runs/<slug>/<run id>/state.json between phases.

Baseline phase (secure a verified baseline for as many problems as possible first):
  1. In parallel: A1 formulates (consulting memory); A5 prepares its independent kit.
  2. C0: A5 reviews the formulation; REVISE -> A1 revises (<= budget formulation_revisions).
  3. A2 builds the first runnable candidate for the top-ranked method.
  4. C1: run the first public case + A5's tiny cases; A5's first-run report goes to both A1 and A2.
     Model defect -> A1 revises, then A2 rebuilds; code defect -> A2 repairs; both -> model first.
  5. C2: all public, tiny, regression and stress cases, time and memory. PASS -> freeze the baseline as
     the incumbent. Disclosed stress failures become regression tests and are replaced (a5.disclose).
     The same failure repeated (same_failure_limit) -> back to the reviewed model or the next method.
  6. C5 release of the baseline (algorithms/<slug>/solve.py), so a verified solver exists early.
Improve phase:
  7. A6 (fora/agents/a6_adversary.py): feature analysis, TRAIN and VALIDATION cases from its knob-based
     generator, then the adversarial loop against the incumbent (defeats join TRAIN, fresh twins join
     VALIDATION). Datasets checked disjoint and recorded (state "datasets"); coverage report (coverage.json).
     Fixed references = the frozen baseline's objectives.
  8. A3 and A4 start separate searches from the same frozen baseline, in parallel (A4 only if applicable;
     else its budget goes to A3). A4's best module is certified; A5 reviews each family's argument.
  9. Four-way comparison on identical cases, seeds and limits, from a clean state: B, H, C, HC (A2
     checks compatibility; incompatible combinations are skipped with the reason).
 10. Choose: correctness first (unresolved failures, invalid cuts, missing outputs, failed public cases
     excluded), then quality vs the fixed references, reliability (timeouts, peak memory, worst
     regressions; failures counted), full deadline; A5 reviews suspicious gains and the proposed winner
     (C3/C4). A rejected candidate never overwrites the incumbent. Record why.
 11. C5 release: clean rerun of the exact package on the public cases and a FRESH sealed final stress set
     (never C2's), Docker replay of the public cases plus a sample of that set, dependency check. Failure ->
     revert to the last verified version.
Stopping: deadline near -> stop generating and verify the incumbent; no baseline -> record unresolved.

Time: one wall-clock budget per problem (budget.compute_minutes) spans both phases. Only time spent inside
a phase counts (state.json "clock"), so a problem waiting for the other problems' baseline pass keeps its
improvement time. Development stages stop `final_testing_minutes` before the deadline so C5 always has
its reserve; the search stage also leaves room for the four-way comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
import tomllib
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from fora import config, coverage, docker_gate, engine, instances, tracks
from fora import problem as problem_loader
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (CRASH, HOLD, INVALID_JSON, MEMORY, NO_OUTPUT, PASS, PUBLIC, REGRESSION, REVISE, STRESS,
                        TIMEOUT, TINY, TOO_LARGE, TRAIN, VALIDATION, Budget, BudgetExceeded, Candidate, Case,
                        Context, Finding, Formulation, Kit, Method, Problem, Report, Review, digest,
                        score)

STATE = "state.json"
KIT = "a5_private/coordinator-kit.json"  # the coordinator's copy of A5's kit (holds the private stress cases)
FORMULATION = "formulation.json"  # the latest reviewed formulation
MISSING = frozenset({CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE})  # no usable output
REVIEW_TRIES = 2
SEARCH_MIN_S = 120  # a search window shorter than this is not worth starting
DECISION_ALLOWANCE_S = 600  # certification, integration and reviews after the searches


# ---------------------------------------------------------------------------------------- state files


def _now() -> float:
    return round(time.time(), 3)


def load_state(run_dir: Path) -> dict:
    path = Path(run_dir) / STATE
    return json.loads(path.read_text()) if path.is_file() else {}


def save_state(run_dir: Path, state: dict) -> None:
    path = Path(run_dir) / STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str))
    os.replace(tmp, path)


def new_state(slug: str, run_id: str) -> dict:
    return {
        "slug": slug, "run_id": run_id, "created": _now(), "phase": None, "status": "new",
        "clock": {"budget_s": None, "spent_s": 0.0, "deadline": None, "phase_started": None},
        "calls_used": {}, "formulation": None, "kit": None, "methods": {"tried": [], "current": None},
        "baseline": None, "incumbent": None, "verified": [], "held": [], "references": {}, "known": {},
        "cases": {}, "datasets": {}, "coverage": None, "comparison": None, "release": None, "releases": [],
        "hypotheses": [], "unresolved": [], "counters": {}, "history": [],
    }


def latest_run(runs_dir: Path, slug: str) -> str | None:
    """The most recent run id of a problem that has a state file."""
    folder = Path(runs_dir) / slug
    if not folder.is_dir():
        return None
    runs = [p for p in folder.iterdir() if (p / STATE).is_file()]
    return max(runs, key=lambda p: ((p / STATE).stat().st_mtime, p.name)).name if runs else None


def parse_sets(items: list[str] | None, toml_path: Path | None = None) -> dict:
    """`section.key=value` (value parsed as TOML, else a string; nested keys like budget.calls.a3=40 merge
    into the current table) -> overrides for config.load."""
    if not items:
        return {}
    raw = tomllib.loads((toml_path or config.ROOT / "fora.toml").read_text())
    touched: dict = {}
    for item in items:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        dotted, text = item.split("=", 1)
        try:
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:
            value = text
        section, *keys = dotted.strip().split(".")
        table = touched.setdefault(section, dict(raw.get(section, {})))
        for key in keys[:-1]:
            table[key] = dict(table.get(key, {}))
            table = table[key]
        table[keys[-1]] = value
    return touched


# ------------------------------------------------------------------------------------------- the run


class _Run:
    """One coordinator process's view of a problem run: state, kit, reviewed formulation, deadlines."""

    def __init__(self, problem: Problem, ctx: Context, state: dict | None = None):
        self.p = problem
        self.ctx = ctx
        self.st = state if state is not None else (load_state(ctx.run_dir) or new_state(problem.slug, ctx.run_dir.name))
        for key, value in new_state(problem.slug, ctx.run_dir.name).items():
            self.st.setdefault(key, value)
        self.b = ctx.settings.budget
        self.reserve = 60.0 * float(self.b.get("final_testing_minutes", 0))
        self.full = ctx.budget.deadline  # the problem's deadline (None in tests: no wall-clock limit)
        self.lock = threading.Lock()
        self.kit = self._load_kit()
        self.reviewed = self._load_formulation()
        self.comparison: dict = {}
        self.winner_why = ""
        self.last_record = ""
        self.reports: dict[str, Report] = {}
        self.selection: list[Case] = []
        self.module = None

    # ----------------------------------------------------------------- records

    def save(self) -> None:
        with self.lock:
            self.st["calls_used"] = dict(self.ctx.budget.used)
            save_state(self.ctx.run_dir, self.st)

    def event(self, stage: str, event: str, **data) -> None:
        with self.lock:
            self.st["history"].append({"time": _now(), "phase": self.st.get("phase"), "stage": stage,
                                       "event": event, **data})
        why = data.get("why") or data.get("decision") or ""
        self.ctx.log(f"{stage}: {event}" + (f" ({why})" if why else ""))
        self.save()

    def unresolved(self, reason: str) -> None:
        if reason not in self.st["unresolved"]:
            self.st["unresolved"].append(reason)
        self.event("stop", "unresolved", why=reason)

    def remember(self, kind: str, record: dict, *, private: bool = False) -> None:
        if self.ctx.memory is None:
            return
        try:
            self.ctx.memory.add(kind, record, problem=self.p.slug, private=private)
        except Exception as error:  # memory is advisory; never fail a stage on it
            self.ctx.log(f"memory: {type(error).__name__}: {error}")

    def _counter(self, name: str) -> int:
        counters = self.st.setdefault("counters", {})
        counters[name] = counters.get(name, 0) + 1
        return counters[name]

    # ----------------------------------------------------------------- kit, formulation, candidates

    def _load_kit(self) -> Kit | None:
        path = self.ctx.run_dir / KIT
        return Kit.from_dict(json.loads(path.read_text())) if path.is_file() else None

    def set_kit(self, kit: Kit) -> None:
        self.kit = kit
        self.ctx.save(KIT, kit.to_dict())
        self.st["kit"] = {"path": KIT, "invariants": len(kit.invariants), "tiny": len(kit.tiny),
                          "stress": len(kit.stress), "regression": [c.name for c in kit.regression],
                          "notes": kit.notes[:500]}
        self.st.setdefault("datasets", {})["stress_c2"] = _dataset("A5", "sealed C2 stress set", kit.stress)
        self.save()

    def _load_formulation(self) -> Formulation | None:
        path = self.ctx.run_dir / FORMULATION
        return Formulation.from_dict(json.loads(path.read_text())) if path.is_file() else None

    def set_reviewed(self, formulation: Formulation, review: Review) -> None:
        self.reviewed = formulation
        self.ctx.save(FORMULATION, formulation.to_dict())
        carried = list(review.untested) + [f.observation for f in review.findings if review.decision != PASS]
        if review.decision != PASS and not carried:
            carried = [f"C0 {review.decision} without a recorded finding (see the C0 review records)"]
        self.st["formulation"] = {"version": formulation.version, "author": formulation.author, "path": FORMULATION,
                                  "c0": review.decision, "untested": carried[:20]}
        self.save()

    def store(self, cand: Candidate) -> str:
        folder = f"solutions/{cand.id}"
        self.ctx.save(f"{folder}/candidate.json", cand.to_dict())
        (self.ctx.run_dir / folder / "solve.py").write_text(engine.compose(cand.solver, cand.strengthening))
        return f"{folder}/candidate.json"

    def entry(self, cand: Candidate, **extra) -> dict:
        return {"id": cand.id, "origin": cand.origin, "method": cand.method, "parent": cand.parent,
                "strengthening": bool(cand.strengthening), "path": self.store(cand), "time": _now()} | extra

    def candidate(self, entry: dict) -> Candidate:
        return Candidate.from_dict(json.loads((self.ctx.run_dir / entry["path"]).read_text()))

    # ----------------------------------------------------------------- time

    def dev_deadline(self) -> None:
        """Development stages stop final_testing_minutes before the deadline (C5's reserve)."""
        if self.full is not None:
            self.ctx.budget.deadline = self.full - self.reserve

    def release_deadline(self, *, grace: bool) -> None:
        if self.full is not None:
            self.ctx.budget.deadline = max(self.full, time.time() + self.reserve) if grace else self.full

    def estimate(self, cases: list[Case]) -> float:
        return sum(c.time_limit + 5 for c in cases) / max(1, self.ctx.workers) + 15

    def need(self, stage: str, seconds: float) -> None:
        left = self.ctx.budget.remaining_s()
        if left < seconds:
            raise BudgetExceeded(f"{stage}: {max(left, 0):.0f} s left before the release reserve, {seconds:.0f} s needed")

    def out_of_time(self) -> bool:
        return self.ctx.budget.remaining_s() <= 0

    def release_tried(self, candidate_id: str) -> bool:
        """A release of this candidate was already attempted in the current phase."""
        return any(r.get("candidate") == candidate_id and r.get("phase") == self.st.get("phase")
                   for r in self.st["releases"])

    # ----------------------------------------------------------------- evaluation and reviews

    def evaluate(self, cand: Candidate, cases: list[Case], label: str) -> Report:
        source = engine.compose(cand.solver, cand.strengthening)
        keep = self.ctx.run_dir / "solutions" / cand.id / label
        report = engine.evaluate(source, cases, slug=self.p.slug, python=self.ctx.python, checker=self.p.checker,
                                 workers=self.ctx.workers, keep=keep)
        self.ctx.save(f"solutions/{cand.id}/{label}.json", report.to_dict())
        self.ctx.log(f"{label} {cand.id}: {report.feasible}/{len(report.results)} feasible")
        return report

    def review(self, checkpoint: str, fn, /, *args, subject: str, author: str, version: int | None = None,
               **kw) -> Review:
        """Call an A5 review (retried once on an error; a review that cannot be obtained is a HOLD) and land the
        decision in the history. A5 writes the shareable record reviews/C<k>-<n>.json itself (next free n); the
        coordinator adds the binding beside it (C<k>-<n>.binding.json) and writes the record itself only when
        A5 wrote none."""
        folder = self.ctx.run_dir / "reviews"
        before = set(self._records(folder, checkpoint))
        started = time.time()
        review = None
        for attempt in range(REVIEW_TRIES):
            try:
                review = fn(*args, **kw)
                if isinstance(review, Review):
                    break
                raise TypeError(f"review returned {type(review).__name__}")
            except BudgetExceeded:
                raise
            except Exception as error:
                review = None
                detail = f"{type(error).__name__}: {str(error)[:300]}"
                self.ctx.log(f"{checkpoint} review attempt {attempt + 1} failed: {detail}")
        if review is None:
            review = Review(checkpoint, HOLD, subject, findings=[Finding(
                observation=f"The A5 review could not be completed ({detail}).", owner="A5", severity="major",
                confirmed=False)])
        self._counter(checkpoint)
        written = [p for p in self._records(folder, checkpoint) if p not in before and p.stat().st_size > 0]
        if written:  # A5's own record of this review
            record = max(written, key=lambda p: int(p.stem.rsplit("-", 1)[1]))
        else:
            record = self._reserve(folder, checkpoint)
            record.write_text(json.dumps(review.to_dict(), indent=2, default=str))
        name = str(record.relative_to(self.ctx.run_dir))
        self.last_record = name
        a5_models, author_models = self._models("a5"), self._models(author.split("+")[-1].lower())
        binding = {"checkpoint": checkpoint, "record": name, "decision": review.decision, "subject": subject,
                   "author": author, "reviewer": "A5", "author_models": author_models, "reviewer_models": a5_models,
                   "same_model": bool(a5_models and author_models and a5_models[0] == author_models[0]),
                   "formulation_version": version if version is not None else (self.reviewed.version if self.reviewed else None),
                   "phase": self.st.get("phase"), "time": _now()}
        binding |= tracks.binding_models(self.ctx.settings, self.ctx.run_dir, author, since=started)  # real models
        if binding["track"] and binding["same_model"] and review.decision == PASS:
            review = tracks.reject_same_model(review, binding)  # inside a track a same-model PASS cannot approve
            binding |= {"decision": review.decision, "same_model_rejected": True}
        record.with_name(record.stem + ".binding.json").write_text(json.dumps(binding, indent=2))
        self.event(checkpoint, "review", decision=review.decision, subject=subject, record=name,
                   owners=sorted({f.owner for f in review.findings if f.confirmed}), untested=review.untested[:10])
        self.keep_witnesses(review)
        audit = review.evidence.get("audit") if isinstance(review.evidence, dict) else None
        if isinstance(audit, dict) and audit.get("corrected") and self.kit is not None:
            self.set_kit(self.kit)  # A5 corrected its verifier in the kit it was given; keep the coordinator's copy
            self.event("A5", "verifier corrected", why=f"{audit.get('requirement')}: {str(audit.get('explanation'))[:200]}")
        for finding in review.findings:
            if finding.confirmed and finding.witness:
                self.remember("failures", {
                    "checkpoint": checkpoint, "subject": subject, "observation": finding.observation,
                    "owner": finding.owner, "requirement": finding.requirement, "hypothesis": finding.hypothesis,
                    "witness": finding.witness, "retest": finding.retest, "severity": finding.severity,
                }, private=self._private(finding))
        return review

    def keep_witnesses(self, review: Review) -> None:
        """A counterexample A5 reproduced becomes a permanent regression case (design section 4, step 6)."""
        rows = review.evidence.get("regression_cases") if isinstance(review.evidence, dict) else None
        if not rows or self.kit is None:
            return
        taken = {c.name for c in (*self.kit.tiny, *self.kit.regression, *self.kit.stress)}
        fresh = []
        for row in rows:
            try:
                case = Case.from_dict(row)
            except (TypeError, ValueError):
                continue
            if case.name not in taken and Path(case.path).is_file():
                fresh.append(replace(case, kind=REGRESSION))
                taken.add(case.name)
        if fresh:
            self.set_kit(replace(self.kit, regression=[*self.kit.regression, *fresh]))
            self.event("A5", "regression cases", why=f"reproduced counterexamples kept: {[c.name for c in fresh]}")

    @staticmethod
    def _records(folder: Path, checkpoint: str) -> list[Path]:
        return [p for p in folder.glob(f"{checkpoint}-*.json") if re.fullmatch(rf"{checkpoint}-\d+\.json", p.name)] \
            if folder.is_dir() else []

    @staticmethod
    def _reserve(folder: Path, checkpoint: str) -> Path:
        """The next free reviews/<checkpoint>-<n>.json, created exclusively (A5 numbers its records the same way)."""
        folder.mkdir(parents=True, exist_ok=True)
        n = 1
        while True:
            path = folder / f"{checkpoint}-{n}.json"
            try:
                os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
                return path
            except FileExistsError:
                n += 1

    def _models(self, role: str) -> list[str]:
        try:
            return list(self.ctx.settings.models(role))
        except (KeyError, AttributeError):
            return []

    def _private(self, finding: Finding) -> bool:
        """A finding that names an undisclosed stress case stays in A5's private memory."""
        text = f"{finding.witness or ''} {finding.observation}"
        if "a5_private" in text:
            return True
        return any(c.name in text or c.path in text for c in (self.kit.stress if self.kit else []))

    def visible(self, report: Report) -> Report:
        """The report as authors may see it: undisclosed stress rows removed, disclosed ones as regression."""
        disclosed = {c.name for c in self.kit.regression} if self.kit else set()
        rows = []
        for r in report.results:
            if r.kind == STRESS:
                if r.case not in disclosed:
                    continue
                r = replace(r, kind=REGRESSION)
            rows.append(r)
        return Report(rows)

    @staticmethod
    def visible_review(review: Review) -> Review:
        evidence = {k: v for k, v in review.evidence.items() if not any(w in k.lower() for w in ("stress", "private"))}
        return replace(review, evidence=evidence)

    def route_feedback(self, review: Review, checkpoint: str) -> None:
        """The first-run report goes to both authors' records, with a separate action for each (even on PASS)."""
        n = self.st["counters"].get(checkpoint, 0)
        shared = self.visible_review(review)
        for owner in ("A1", "A2"):
            self.ctx.save(f"{owner.lower()}/feedback-{checkpoint}-{n}.json", {
                "checkpoint": checkpoint, "decision": review.decision, "subject": review.subject,
                "action": review.feedback.get(owner, ""),
                "findings": [f.__dict__ for f in review.findings if f.owner == owner],
                "other_findings": [f.__dict__ for f in review.findings if f.owner != owner],
                "untested": review.untested, "evidence": shared.evidence,
            })

    # ----------------------------------------------------------------- baseline phase

    def begin(self, phase: str) -> None:
        self.st["phase"] = phase
        self.st["status"] = "running"
        self.st["clock"]["phase_started"] = _now()
        if self.full is not None:
            self.st["clock"]["deadline"] = self.full
        self.event(phase, "start", why=f"{self.ctx.budget.remaining_s() / 60:.1f} min left")

    def end(self) -> None:
        clock = self.st["clock"]
        if clock.get("phase_started"):
            clock["spent_s"] = round(float(clock.get("spent_s") or 0.0) + time.time() - clock["phase_started"], 1)
            clock["phase_started"] = None
        if self.full is not None:
            self.ctx.budget.deadline = self.full
        if self.st["status"] == "running":
            self.st["status"] = ("released" if (self.st.get("incumbent") or {}).get("released")
                                 else "verified" if self.st.get("incumbent") else "unresolved")
        self.save()

    def baseline_phase(self) -> dict:
        self.begin("baseline")
        try:
            inc = self.st.get("incumbent")
            if inc:
                self.event("baseline", "skip", why=f"baseline {inc['id']} already verified"
                           + ("" if inc.get("released") else "; retrying its release"))
            self.dev_deadline()
            try:
                if not inc:
                    self._baseline_body()
            except BudgetExceeded as error:
                self.event("budget", "stop", why=str(error))
                if not self.st.get("incumbent"):
                    self.unresolved(f"budget spent before a verified baseline: {error}")
            except Exception as error:
                self.event("error", "exception", why=f"{type(error).__name__}: {error}",
                           trace=traceback.format_exc()[-3000:])
                if not self.st.get("incumbent"):
                    self.unresolved(f"baseline phase failed: {type(error).__name__}: {error}")
            inc = self.st.get("incumbent")
            if inc and not inc.get("released") and not self.release_tried(inc["id"]):
                self.release(grace=True)  # a verified (C2) baseline that has not passed C5 yet
            return self.st
        finally:
            self.end()

    def _baseline_body(self) -> None:
        ctx = self.ctx
        # 1. A1 formulates while A5 prepares its independent kit from the specification alone.
        formulation, kit = None, None
        if self.reviewed is None or self.kit is None:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(self._retry, "A1 formulate", a1.formulate, self.p, ctx) if self.reviewed is None else None
                f5 = pool.submit(self._retry, "A5 prepare", a5.prepare, self.p, ctx) if self.kit is None else None
                formulation = f1.result() if f1 else None
                try:
                    kit = f5.result() if f5 else self.kit
                except BudgetExceeded:
                    raise
                except Exception as error:
                    kit = Kit(invariants=[], verifier="", tiny=[], stress=[],
                              notes=f"A5 prepare failed: {type(error).__name__}: {error}")
                    self.event("A5", "prepare failed", why=kit.notes)
            self.set_kit(kit)
            self.event("A5", "kit", why=f"{len(kit.tiny)} tiny, {len(kit.stress)} stress, {len(kit.invariants)} invariants")
            self.coverage()
        # 2. C0
        if self.reviewed is None:
            from fora import dossier  # A1's literature stage runs inside a1.formulate

            found = dossier.load(ctx.run_dir)
            if found is not None:
                self.event("A1", "literature", why=dossier.summary(found))
            self.event("A1", "formulation", why=f"v{formulation.version}: {len(formulation.requirements)} requirements, "
                       f"{len(formulation.methods)} methods")
            formulation, review = self.c0(formulation)
            self.set_reviewed(formulation, review)
        # 3-6. Build, first run, baseline, release; next method on repeated failure.
        tried = self.st["methods"]["tried"]
        method = self.next_method(tried)
        while method is not None:
            tried.append(method.name)
            self.st["methods"]["current"] = method.name
            self.event("method", "start", why=f"{method.name} ({method.family})")
            if self.develop(method):
                return
            method = self.next_method(tried)
        held = f"; held candidates: {[h['id'] for h in self.st['held']]}" if self.st["held"] else ""
        self.unresolved(f"no method produced a verified baseline (tried {tried}){held}")

    def _retry(self, what: str, fn, *args):
        for attempt in range(2):
            try:
                return fn(*args)
            except BudgetExceeded:
                raise
            except Exception as error:
                self.ctx.log(f"{what} attempt {attempt + 1} failed: {type(error).__name__}: {str(error)[:300]}")
                if attempt == 1:
                    raise

    def c0(self, formulation: Formulation) -> tuple[Formulation, Review]:
        """C0: A5 reviews the formulation; REVISE -> A1 revises, at most formulation_revisions times. HOLD, or
        REVISE after the last revision, proceeds with the reviewed model and carries the open points."""
        limit = int(self.b.get("formulation_revisions", 2))
        revisions = 0
        while True:
            review = self.review("C0", a5.review_formulation, self.p, self.kit, formulation, self.ctx,
                                 subject=f"formulation v{formulation.version}", author=formulation.author or "A1",
                                 version=formulation.version)
            if review.decision == PASS:
                return formulation, review
            if review.decision == HOLD:
                self.event("C0", "hold", why="proceeding with the reviewed model; untested assumptions carried")
                return formulation, review
            if revisions >= limit:
                self.event("C0", "revisions exhausted",
                           why=f"still REVISE after {revisions} revisions; proceeding with v{formulation.version}, "
                               "findings carried as untested assumptions")
                return formulation, review
            try:
                formulation = a1.revise(self.p, formulation, self.visible_review(review), self.ctx)
            except BudgetExceeded:
                raise
            except Exception as error:
                self.event("A1", "revise failed", why=f"{type(error).__name__}: {error}")
                return formulation, review
            revisions += 1
            self.event("A1", "revised", why=f"formulation v{formulation.version}")

    def next_method(self, tried: list[str]) -> Method | None:
        if self.reviewed is None:
            return None
        try:
            return a1.next_method(self.reviewed, list(tried))
        except Exception as error:
            self.ctx.log(f"a1.next_method failed ({type(error).__name__}: {error}); using the ranked list")
            rest = [m for m in sorted(self.reviewed.methods, key=lambda m: m.rank) if m.name not in tried]
            return rest[0] if rest else None

    def same_method(self, method: Method) -> Method:
        """After a formulation revision, the revised entry for the method being developed (if it kept its name)."""
        for m in self.reviewed.methods if self.reviewed else []:
            if m.name == method.name:
                return m
        return method

    def build(self, method: Method) -> Candidate | None:
        try:
            cand = a2.build(self.p, self.reviewed, method, self.ctx)
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A2", "build failed", why=f"{method.name}: {type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "built", why=f"{cand.id} for {method.name}")
        return cand

    def repair(self, cand: Candidate, review: Review, report: Report) -> Candidate | None:
        try:
            new = a2.repair(self.p, self.reviewed, cand, self.visible_review(review), self.ctx, self.visible(report))
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A2", "repair failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "repaired", why=f"{cand.id} -> {new.id}")
        return new

    @staticmethod
    def owners(review: Review) -> set[str]:
        """The authors a C1/C2 review asks to act: owners of its confirmed findings. Review.owners() also counts
        every feedback key, and A5 writes feedback for both A1 and A2 at every C1, so it cannot route."""
        return {f.owner for f in review.findings if f.confirmed and f.owner in ("A1", "A2")}

    @staticmethod
    def signature(report: Report | None, review: Review) -> tuple:
        """Failure signature: status + message prefix (digits normalised) per failed case; the confirmed
        findings when every case passed."""
        rows = [] if report is None else [r for r in report.results if not r.ok]
        if rows:
            return tuple(sorted((r.case, r.status, re.sub(r"\d+", "#", r.message)[:48]) for r in rows))
        return tuple(sorted((f.owner, f.requirement or "", re.sub(r"\d+", "#", f.observation)[:48])
                            for f in review.findings if f.confirmed))

    def develop(self, method: Method) -> bool:
        """Steps 3-6 for one method. True once a baseline is frozen (released or not)."""
        repair_limit = int(self.b.get("repairs", 3))
        same_limit = max(1, int(self.b.get("same_failure_limit", 2)))
        revision_limit = int(self.b.get("formulation_revisions", 2))
        cand = self.build(method)
        if cand is None:
            return False
        repairs = revisions = rebuilds = 0
        seen: Counter = Counter()
        stage = "C1"
        frozen = False
        for _step in range(4 * (repair_limit + revision_limit + 3)):
            if stage == "C1":
                cases = [self.p.public[0], *self.kit.tiny, *self.kit.regression]
                self.need("C1", self.estimate(cases))
                report = self.evaluate(cand, cases, f"C1-{self.st['counters'].get('C1', 0) + 1}")
                review = self.review("C1", a5.review_first_run, self.p, self.kit, self.reviewed, cand, report, self.ctx,
                                     subject=cand.id, author="A2")
                self.route_feedback(review, "C1")
                if review.decision in (PASS, HOLD):
                    if review.decision == HOLD:
                        self.event("C1", "hold", why="continuing to C2 with the untested assumptions carried")
                    stage = "C2"
                    continue
            else:
                cases = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress]
                self.need("C2", self.estimate(cases))
                report = self.evaluate(cand, cases, f"C2-{self.st['counters'].get('C2', 0) + 1}")
                review = self.review("C2", a5.review_baseline, self.p, self.kit, self.reviewed, cand, report, self.ctx,
                                     subject=cand.id, author="A2")
                disclosed = [n for n in (review.evidence.get("disclosed") or []) if isinstance(n, str)]
                if disclosed:
                    self.disclose(disclosed)
                if review.decision == PASS:
                    self.freeze(cand, review)
                    frozen = True
                    record = self.release(grace=True)
                    if record["passed"]:
                        return True
                    if repairs >= repair_limit:
                        self.event("C5", "baseline kept unreleased", why="repair budget spent after a failed release")
                        return True
                    review = record["review_obj"]
                    report = record["report_obj"]
                elif review.decision == HOLD and not self.owners(review):
                    self.held(cand, review)
                    return frozen
            # REVISE (or an actionable HOLD at C2, or a failed release of the frozen baseline): route by owner.
            seen[self.signature(report, review)] += 1
            new = None
            while new is None:
                hit = max(seen.values()) >= same_limit
                if hit or repairs >= repair_limit:
                    why = "same failure repeated" if hit else f"{repairs} repairs used"
                    if rebuilds >= 1 or frozen:
                        self.event("method", "switch", why=f"{why}; leaving {method.name}")
                        return frozen
                    rebuilds += 1
                    repairs = 0
                    seen.clear()
                    self.event("method", "back to the reviewed model", why=f"{why}; fresh build of {method.name} "
                               f"from formulation v{self.reviewed.version}")
                    new = self.build(method)
                    if new is None:
                        return frozen
                    stage = "C1"
                    break
                owners = self.owners(review) or {"A2"}
                if "A1" in owners and revisions < revision_limit and not frozen:
                    revisions += 1
                    try:
                        revised = a1.revise(self.p, self.reviewed, self.visible_review(review), self.ctx)
                    except BudgetExceeded:
                        raise
                    except Exception as error:
                        self.event("A1", "revise failed", why=f"{type(error).__name__}: {error}")
                        revised = None
                    if revised is not None:
                        self.event("A1", "revised", why=f"formulation v{revised.version} (model first)")
                        revised, c0 = self.c0(revised)  # the corrected model is reviewed before A2 changes code
                        self.set_reviewed(revised, c0)
                        method = self.same_method(method)
                        # both owners: A2 revises its implementation against the corrected model;
                        # model only: A2 builds afresh from it
                        new = self.repair(cand, review, report) if "A2" in owners else self.build(method)
                        stage = "C1"
                        if new is None:
                            seen[("unrunnable",)] += same_limit  # escalate
                        continue
                repairs += 1
                new = self.repair(cand, review, report)
                if new is None:
                    seen[("unrunnable",)] += same_limit  # escalate
            cand = new
        self.event("method", "step limit", why=method.name)
        return frozen

    def disclose(self, names: list[str], pool: list[Case] | None = None) -> None:
        try:
            kit = a5.disclose(self.p, self.kit, names, self.ctx, **({"pool": pool} if pool else {}))
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A5", "disclose failed", why=f"{type(error).__name__}: {error}")
            return
        self.set_kit(kit)
        self.event("A5", "disclosed", why=f"{len(names)} stress failures became regression tests")

    def freeze(self, cand: Candidate, review: Review) -> None:
        previous = self.st.get("incumbent")
        entry = self.entry(cand, verified=True, released=False, checkpoint="C2",
                           untested=review.untested[:10], why="C2 PASS: frozen baseline")
        self.st["baseline"] = entry
        self.st["incumbent"] = entry
        self.event("C2", "baseline frozen", why=f"{cand.id} ({cand.method})"
                   + (f", replaces unreleased {previous['id']}" if previous else ""))
        self.remember("experiments", {"event": "baseline", "candidate": cand.id, "origin": cand.origin,
                                      "method": cand.method, "formulation": self.reviewed.version if self.reviewed else None,
                                      "decision": "frozen", "reason": "C2 PASS"})

    def held(self, cand: Candidate, review: Review) -> None:
        self.st["held"].append(self.entry(cand, checkpoint=review.checkpoint, decision=review.decision,
                                          findings=[f.observation[:200] for f in review.findings][:5]))
        self.event(review.checkpoint, "held", why=f"{cand.id}: inconclusive evidence without an owner to act")

    # ----------------------------------------------------------------- improve phase

    def improve_phase(self) -> dict:
        self.begin("improve")
        try:
            if not self.st.get("incumbent"):
                self.unresolved("no verified baseline to improve")
                return self.st
            if self.kit is None:
                self.kit = Kit(invariants=[], verifier="", tiny=[], stress=[], notes="no kit recorded")
            self.dev_deadline()
            try:
                self._improve_body()
            except BudgetExceeded as error:
                self.event("budget", "stop", why=f"{error}; verifying the incumbent")
            except Exception as error:
                self.event("error", "exception", why=f"{type(error).__name__}: {error}",
                           trace=traceback.format_exc()[-3000:])
            inc = self.st.get("incumbent")
            if inc and not inc.get("released") and not self.release_tried(inc["id"]):
                self.release(grace=True)  # the last verified version has no passing release yet
            return self.st
        finally:
            self.end()

    def _improve_body(self) -> None:
        p = self.p
        self.need("synthetic cases", 60)
        base = self.candidate(self.st["baseline"])
        incumbent = self.candidate(self.st["incumbent"])
        # 7. A6's datasets (and its adversarial loop against the incumbent); fixed references from the baseline.
        train, validation = self.synthetic(incumbent)
        kit = self.kit
        reference_cases = [*p.public, *train, *validation, *kit.tiny, *kit.regression]
        self.need("references", self.estimate(reference_cases))
        report = self.evaluate(base, reference_cases, "reference")
        references = report.objectives()
        known = {r.case: [r.solution] for r in report.results if r.ok and r.solution}
        self.st["references"] = references
        self.st["known"] = known
        self.event("references", "fixed", why=f"{len(references)}/{len(reference_cases)} cases have a baseline objective")
        visible_names = {c.name for c in (*p.public, *train, *kit.tiny, *kit.regression)}  # never validation
        search_cases = [*p.public, *train]
        search_refs = {k: v for k, v in references.items() if k in {c.name for c in search_cases}}
        known_visible = {k: v for k, v in known.items() if k in visible_names}
        selection_cases = [*p.public, *validation, *kit.tiny, *kit.regression]
        # 8. A3 and A4 in parallel from the same frozen baseline.
        evolved, modules = self.searches(base, search_cases, search_refs, known_visible, selection_cases)
        module = self.admit(base, modules, known_visible) if modules else None
        # 9. Four-way comparison.  10. Selection.
        rows = self.compare(base, incumbent, evolved, module, selection_cases, references)
        winner = self.choose(rows, incumbent, references)
        # 11. Release of a new incumbent; revert on failure.
        if winner is not None:
            self.promote(winner)

    def synthetic(self, incumbent: Candidate) -> tuple[list[Case], list[Case]]:
        """A6: TRAIN (A3/A4 search) and VALIDATION (selection) cases plus the adversarial loop against the
        incumbent (its source is run by the engine, never shown to A6). Disjointness is checked by content
        against every other dataset; datasets and coverage are recorded."""
        seed = int(digest(f"{self.p.slug}/{self.ctx.run_dir.name}"), 16) % 1_000_000
        source = engine.compose(incumbent.solver, incumbent.strengthening)
        cases: dict[str, list[Case]] = {TRAIN: [], VALIDATION: []}
        adversarial: dict = {}
        try:
            built = a6.build(self.p, self.ctx, out_dir=self.ctx.run_dir / "cases", seed=seed, incumbent=source)
        except BudgetExceeded as error:
            if self.out_of_time():
                raise
            self.event("cases", "A6 skipped", why=str(error))
        except Exception as error:
            self.event("cases", "A6 failed", why=f"{type(error).__name__}: {str(error)[:300]}")
        else:
            adversarial = built["adversarial"]
            cases[TRAIN] = built["train"] + adversarial.get("train", [])
            cases[VALIDATION] = built["validation"] + adversarial.get("validation", [])
            self.event("A6", "datasets", why=f"{len(built['train'])} train, {len(built['validation'])} validation, "
                       f"{len(adversarial.get('train', []))} adversarial defeat(s) of {len(adversarial.get('rows', []))} "
                       f"probes in {built['seconds']:.0f} s")
        others = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress]
        cases[TRAIN], dropped = _disjoint(cases[TRAIN], others)
        cases[VALIDATION], dropped2 = _disjoint(cases[VALIDATION], others + cases[TRAIN])
        self.st["cases"] = {kind: [c.to_dict() for c in rows] for kind, rows in cases.items()}
        datasets = self.st.setdefault("datasets", {})
        datasets["train"] = _dataset("A6", "A3/A4 search only", cases[TRAIN])
        datasets["validation"] = _dataset("A6", "selection (C3/C4) only, never the searches", cases[VALIDATION])
        datasets["adversarial"] = {"probes": len(adversarial.get("rows", [])),
                                   "kept": [c.name for c in adversarial.get("train", [])],
                                   "twins": [c.name for c in adversarial.get("validation", [])],
                                   "minutes": adversarial.get("minutes"), "calls": adversarial.get("calls"),
                                   "record": "cases/adversarial/adversarial.json"}
        if dropped or dropped2:
            datasets["overlaps_dropped"] = dropped + dropped2
        self.event("cases", "synthetic", why=f"{len(cases[TRAIN])} train, {len(cases[VALIDATION])} validation"
                   + (f"; dropped duplicates {dropped + dropped2}" if dropped or dropped2 else ""))
        self.coverage()
        return cases[TRAIN], cases[VALIDATION]

    def coverage(self, final: list[Case] | None = None) -> None:
        """Write coverage.json (features exercised per dataset, scale reached, witness rate, gaps). Advisory:
        a failure is logged, never fatal. Holds counts only, so sealed names stay out of it."""
        try:
            run = self.ctx.run_dir
            spec_file, detector_file = run / "cases" / "a6" / "spec.json", run / "cases" / "a6" / "detector.py"
            spec = json.loads(spec_file.read_text()) if spec_file.is_file() else {}
            features = [f for f in spec.get("features", []) if f.get("source") == "statement"]
            detector = detector_file.read_text() if detector_file.is_file() else None
            stored = self.st.get("cases") or {}
            kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
            datasets = {"tiny": list(kit.tiny), "train": [Case.from_dict(c) for c in stored.get(TRAIN, [])],
                        "validation": [Case.from_dict(c) for c in stored.get(VALIDATION, [])],
                        "stress": list(kit.stress), "regression": list(kit.regression)}
            if final is not None:
                datasets["final_stress"] = list(final)
            records = {}
            for folder in ("cases/train", "cases/validation", "cases/adversarial", "a5_private/cases"):
                records |= instances.records(run / folder)
            for folder in sorted((run / "a5_private" / "final").glob("*")) if (run / "a5_private" / "final").is_dir() else []:
                records |= instances.records(folder)
            rows_file = run / "a5_private" / "coverage-rows.json"  # measurements, keyed by (sealed) names
            rows = json.loads(rows_file.read_text()) if rows_file.is_file() else {}
            report = coverage.report(self.p, self.ctx, datasets, features=features, detector=detector,
                                     records=records, rows=rows)
            rows_file.parent.mkdir(parents=True, exist_ok=True)
            rows_file.write_text(json.dumps(report.pop("_rows")))
            self.st["coverage"] = {"path": "coverage.json", "summary": report["summary"][:600],
                                   "gaps": [f"{g['dataset']}: {g['feature']}" for g in report["gaps"]][:20]}
            self.save()
        except Exception as error:
            self.ctx.log(f"coverage: {type(error).__name__}: {str(error)[:300]}")

    def searches(self, base: Candidate, cases: list[Case], refs: dict, known: dict,
                 selection: list[Case]) -> tuple[list[Candidate], list]:
        ctx, b = self.ctx, self.b
        try:
            applicable = bool(a4.applicable(base))
        except Exception as error:
            applicable = False
            self.ctx.log(f"a4.applicable failed: {type(error).__name__}: {error}")
        iterations3 = int(b.get("evolution_iterations", 16))
        iterations4 = int(b.get("research_iterations", 10))
        if not applicable:
            iterations3 += iterations4
            budget = ctx.budget  # the searches have not started: no concurrent charges yet
            spare = budget.left("a4")
            if 0 < spare < 10**9 and "a3" in budget.calls:
                budget.calls["a3"] += spare
                budget.calls["a4"] = budget.used.get("a4", 0)
            self.event("A4", "not applicable", why=f"no MIP model export / cut hook; A3 gets {iterations3} iterations")
        # Leave room for the comparison of up to four variants and the decisions after the searches.
        reserve = 4 * self.estimate(selection) + DECISION_ALLOWANCE_S
        window = ctx.budget.remaining_s() - reserve
        if window < SEARCH_MIN_S:
            self.event("search", "skipped", why=f"{max(window, 0):.0f} s for searches after reserving the comparison")
            return [], []
        dev = ctx.budget.deadline
        if dev is not None:
            ctx.budget.deadline = dev - reserve
        evolved, modules = [], []
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f3 = pool.submit(a3.evolve, self.p, base, self.reviewed, cases, refs, ctx,
                                 out_dir=ctx.run_dir / "evolution", iterations=iterations3)
                f4 = pool.submit(a4.research, self.p, self.reviewed, base, cases, refs, known, ctx,
                                 out_dir=ctx.run_dir / "research", iterations=iterations4) if applicable else None
                for name, future in (("A3", f3), ("A4", f4)):
                    if future is None:
                        continue
                    try:
                        found = list(future.result() or [])
                    except BudgetExceeded as error:
                        found = []
                        self.event(name, "budget", why=str(error))
                    except Exception as error:
                        found = []
                        self.event(name, "failed", why=f"{type(error).__name__}: {str(error)[:300]}")
                    if name == "A3":
                        evolved = found
                    else:
                        modules = found
        finally:
            ctx.budget.deadline = dev
        for cand in evolved:
            self.store(cand)
        self.event("search", "done", why=f"A3 {len(evolved)} candidates, A4 {len(modules)} modules")
        return evolved, modules

    def admit(self, base: Candidate, modules: list, known: dict):
        """Certify A4's modules (best first) on small cases; A5 reviews the proof of each family left open.
        Only a module whose every family is certified or proved enters the comparison."""
        small = [self.p.public[0], *self.kit.tiny]
        small_known = {k: v for k, v in known.items() if k in {c.name for c in small}}
        for index, module in enumerate(modules):
            try:
                module = a4.certify(self.p, base, module, small, small_known, self.ctx)
            except BudgetExceeded:
                raise
            except Exception as error:
                self.event("A4", "certify failed", why=f"{type(error).__name__}: {str(error)[:300]}")
                continue
            statuses = {f: module.admission.get(f, {}).get("status", "open") for f in module.families}
            if "refuted" not in statuses.values():
                for family, status in statuses.items():
                    if status != "open":
                        continue
                    review = self.review("C4", a5.review_validity, self.p, self.kit, self.reviewed, family,
                                         module.arguments.get(family, ""), dict(module.admission.get(family, {})),
                                         self.ctx, subject=f"family {family}", author="A4")
                    if review.decision == PASS:
                        module.admission[family] = {**module.admission.get(family, {}), "status": "proved",
                                                    "review": self.last_record}
            statuses = {f: module.admission.get(f, {}).get("status", "open") for f in module.families}
            self.ctx.save(f"research/module-{index + 1}.json", module.to_dict())
            if module.admitted():
                self.event("A4", "admitted", why=f"module {index + 1}: {statuses}")
                for family in module.families:
                    self.remember("mathematics", {"family": family, "argument": module.arguments.get(family, ""),
                                                  "status": statuses[family], "conjecture": False})
                return module
            hypothesis = {"module": f"research/module-{index + 1}.json", "families": statuses,
                          "why": "not every family certified or proved; kept outside the verified solver"}
            self.st["hypotheses"].append(hypothesis)
            self.event("A4", "excluded", why=f"module {index + 1}: {statuses}")
            for family in module.families:
                self.remember("mathematics", {"family": family, "argument": module.arguments.get(family, ""),
                                              "status": statuses[family], "conjecture": True,
                                              "witness": module.admission.get(family, {}).get("witness")})
        return None

    def integrate(self, solver: Candidate, module) -> tuple[Candidate | None, str]:
        try:
            cand, reason = a2.integrate(self.p, solver, module.code, self.ctx)
        except BudgetExceeded:
            raise
        except Exception as error:
            return None, f"integration failed: {type(error).__name__}: {str(error)[:300]}"
        if cand is not None:
            self.store(cand)
        return cand, reason

    def compare(self, base: Candidate, incumbent: Candidate, evolved: list[Candidate], module,
                cases: list[Case], references: dict) -> list[dict]:
        """B, H, C, HC (and the incumbent I when it is not the baseline) on identical cases and limits; each
        run in fresh temporary folders. Skipped combinations keep their reason."""
        variants: list[tuple[str, Candidate | None, str | None]] = [("B", base, None)]
        if incumbent.id != base.id:
            variants.append(("I", incumbent, None))
        h = evolved[0] if evolved else None
        variants.append(("H", h, None if h else "A3 found no candidate better than the baseline on training"))
        if module is None:
            why = "no admitted A4 module" if a4_applicable_safe(base) else "A4 not applicable to the baseline"
            variants += [("C", None, why), ("HC", None, why)]
        else:
            c, why = self.integrate(base, module)
            variants.append(("C", c, None if c else f"incompatible: {why}"))
            if h is None:
                variants.append(("HC", None, "no A3 candidate to combine"))
            else:
                hc, why = self.integrate(h, module)
                variants.append(("HC", hc, None if hc else f"incompatible: {why}"))
        known_feasible = set(references) | {c.name for c in cases if c.kind == REGRESSION and
                                            (c.expected or {}).get("feasible") is not False} \
            | {c.name for c in cases if c.kind == TINY and (c.expected or {}).get("feasible") is True}
        rows, reports = [], {}
        for name, cand, skipped in variants:
            if cand is None:
                rows.append({"variant": name, "candidate": None, "skipped": skipped})
                self.event("compare", f"{name} skipped", why=skipped)
                continue
            try:
                self.need(f"compare {name}", self.estimate(cases))
            except BudgetExceeded as error:
                if name in ("B", "I"):
                    raise
                rows.append({"variant": name, "candidate": cand.id, "skipped": f"no time: {error}"})
                self.event("compare", f"{name} skipped", why=str(error))
                continue
            reports[name] = self.evaluate(cand, cases, "compare")
            rows.append({"variant": name, "candidate": cand.id, "origin": cand.origin, "skipped": None,
                         "report": f"solutions/{cand.id}/compare.json", "_cand": cand})
        anchor = reports.get("I") or reports["B"]
        self.reports, self.selection, self.module = reports, list(cases), module
        for row in rows:
            if row["skipped"]:
                continue
            row.update(self.measure(row["_cand"], reports[row["variant"]], anchor, references, known_feasible, module))
        self.comparison = {"time": _now(), "cases": [{"name": c.name, "kind": c.kind, "limit": c.time_limit} for c in cases],
                           "references": references, "threshold": float(self.b.get("threshold", 0.0)),
                           "rows": rows, "per_case": {k: [r.to_dict() for r in v.results] for k, v in reports.items()}}
        self.save_comparison()
        return rows

    def measure(self, cand: Candidate, report: Report, anchor: Report, references: dict, known_feasible: set,
                module) -> dict:
        direction = self.p.direction
        public_failed = [r.case for r in report.of(PUBLIC) if not r.ok]
        unknown = {c.name for c in self.selection if c.kind in (TRAIN, VALIDATION, STRESS)
                   and (c.expected or {}).get("feasible") is not True and c.name not in known_feasible}
        missing = [r.case for r in report.results if r.status in MISSING and r.case not in unknown]  # feasibility-unknown cases never block
        known_failed = [r.case for r in report.results if not r.ok and r.case in known_feasible]
        blockers = []
        if public_failed:
            blockers.append(f"failed public cases {public_failed}")
        if known_failed:
            blockers.append(f"failed known-feasible cases {known_failed}")
        if missing:
            blockers.append(f"missing outputs {missing}")
        if cand.strengthening and (module is None or cand.strengthening.strip() != module.code.strip()
                                   or not module.admitted()):
            blockers.append("invalid or unverified cuts: the strengthening differs from the admitted module")

        def per_case(rep: Report) -> dict[str, float]:
            out = {}
            for r in rep.results:
                ref = references.get(r.case)
                out[r.case] = 0.0 if not (r.ok and r.objective is not None) else (
                    1.0 if ref is None else score(r.objective, ref, direction))
            return out

        mine, theirs = per_case(report), per_case(anchor)
        deltas = [mine[c] - theirs[c] for c in mine if c in theirs]
        peaks = [r.peak_mb for r in report.results if r.peak_mb is not None]
        validation = report.of(VALIDATION)
        return {
            "quality": round(report.quality(direction, references), 6),
            "validation": {"ok": sum(r.ok for r in validation), "total": len(validation),
                           "quality": round(report.quality(direction, references, VALIDATION), 6) if validation else None},
            "failures": sum(not r.ok for r in report.results),
            "timeouts": sum(r.status == TIMEOUT for r in report.results),
            "peak_mb": max(peaks) if peaks else None,
            "worst": round(min(deltas), 6) if deltas else 0.0,
            "time_share": round(report.time_share(), 6),
            "blockers": blockers,
            "eligible": not blockers,
        }

    def save_comparison(self) -> None:
        clean = dict(self.comparison)
        clean["rows"] = [{k: v for k, v in row.items() if not k.startswith("_")} for row in self.comparison["rows"]]
        self.ctx.save("comparison.json", clean)
        self.st["comparison"] = "comparison.json"
        self.save()

    def choose(self, rows: list[dict], incumbent: Candidate, references: dict) -> Candidate | None:
        """Correctness first, then quality vs the fixed references, then reliability, then time share. The
        proposed winner needs A5's PASS (C3; C4 when it carries an A4 module) and a quality gain above
        budget.threshold over the incumbent; otherwise the incumbent stays."""
        threshold = float(self.b.get("threshold", 0.0))
        anchor = next(r for r in rows if r["variant"] == ("I" if any(r["variant"] == "I" for r in rows) else "B"))
        decisions = []
        challengers = [r for r in rows if r["variant"] in ("H", "C", "HC") and not r["skipped"]]
        gainers = []
        for row in challengers:
            gain = row["quality"] - anchor["quality"]
            row["gain"] = round(gain, 6)
            if row["blockers"]:
                why = "blocked: " + "; ".join(row["blockers"])
            elif gain <= threshold:
                why = f"no reproducible gain: quality {row['quality']:.6f} vs incumbent {anchor['quality']:.6f}"
            else:
                gainers.append(row)
                continue
            decisions.append({"variant": row["variant"], "candidate": row["candidate"], "decision": "rejected", "why": why})
            self.remember("experiments", {"event": "selection", "candidate": row["candidate"], "variant": row["variant"],
                                          "origin": row["origin"], "parent": incumbent.id, "quality": row["quality"],
                                          "decision": "rejected", "reason": why})
        ordered, pool = [], sorted(gainers, key=lambda r: -r["quality"])
        while pool:  # within the threshold band of the best quality, reliability then time share decide
            band = [r for r in pool if pool[0]["quality"] - r["quality"] <= threshold]
            band.sort(key=lambda r: (r["failures"], r["timeouts"], -r["worst"], r["peak_mb"] or 0.0, r["time_share"]))
            ordered += band
            pool = [r for r in pool if r not in band]
        winner = None
        for row in ordered:
            cand = row["_cand"]
            checkpoint = "C4" if cand.strengthening else "C3"
            evidence = {"candidate": self.reports[row["variant"]].to_dict(),
                        "incumbent": (self.reports.get("I") or self.reports["B"]).to_dict(),
                        "table": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                        "references": references, "proposed": row["variant"], "threshold": threshold,
                        "incumbent_id": incumbent.id,
                        "admission": self.module.admission if cand.strengthening and self.module else None}
            try:
                review = self.review(checkpoint, a5.review_candidate, self.p, self.kit, incumbent, cand, evidence,
                                     self.ctx, checkpoint=checkpoint, formulation=self.reviewed, cases=self.selection,
                                     subject=cand.id, author=cand.origin)
            except BudgetExceeded as error:
                decisions.append({"variant": row["variant"], "candidate": cand.id, "decision": "unreviewed",
                                  "why": f"no review within budget: {error}"})
                break
            if review.decision == PASS:
                why = (f"{row['variant']} quality {row['quality']:.6f} vs incumbent {anchor['quality']:.6f} "
                       f"(gain {row['gain']:.6f} > {threshold}); A5 {checkpoint} PASS")
                decisions.append({"variant": row["variant"], "candidate": cand.id, "decision": "promoted", "why": why})
                winner = cand
                winner.metrics = dict(winner.metrics) | {"selection": {k: row[k] for k in (
                    "quality", "gain", "failures", "timeouts", "peak_mb", "worst", "time_share", "validation")}}
                self.remember("experiments", {"event": "selection", "candidate": cand.id, "variant": row["variant"],
                                              "origin": cand.origin, "parent": incumbent.id, "quality": row["quality"],
                                              "decision": "promoted", "reason": why})
                self.winner_why = why
                break
            why = f"A5 {checkpoint} {review.decision}: " + "; ".join(f.observation[:160] for f in review.findings[:3])
            decisions.append({"variant": row["variant"], "candidate": cand.id, "decision": "rejected", "why": why})
            self.remember("experiments", {"event": "selection", "candidate": cand.id, "variant": row["variant"],
                                          "origin": cand.origin, "parent": incumbent.id, "quality": row["quality"],
                                          "decision": "rejected", "reason": why})
        self.comparison["decisions"] = decisions
        self.comparison["winner"] = winner.id if winner else None
        self.comparison["why"] = self.winner_why if winner else "incumbent kept: no eligible candidate with a reviewed gain"
        self.save_comparison()
        self.event("select", "winner" if winner else "incumbent kept", why=self.comparison["why"])
        return winner

    def promote(self, winner: Candidate) -> None:
        previous = self.st["incumbent"]
        self.st["verified"].append(previous)
        self.st["incumbent"] = self.entry(winner, verified=True, released=False,
                                          checkpoint="C4" if winner.strengthening else "C3", why=self.winner_why,
                                          selection=winner.metrics.get("selection"))
        self.event("select", "promoted", why=f"{winner.id} ({winner.origin}) replaces {previous['id']}")
        if self.full is not None and self.full - time.time() < self.reserve / 3:
            self.revert(previous, "no time left for the release check")
            return
        record = self.release(grace=False)
        if not record["passed"]:
            self.revert(previous, f"C5 failed: {record['why']}")

    def revert(self, previous: dict, why: str) -> None:
        rejected = self.st["incumbent"]
        if self.st["verified"] and self.st["verified"][-1]["id"] == previous["id"]:
            self.st["verified"].pop()
        self.st["incumbent"] = previous
        self.event("C5", "reverted", why=f"{rejected['id']} -> {previous['id']}: {why}")
        self.remember("experiments", {"event": "release", "candidate": rejected["id"], "origin": rejected["origin"],
                                      "decision": "reverted", "reason": why})

    # ----------------------------------------------------------------- C5 release

    def release(self, *, grace: bool) -> dict:
        """C5 for the incumbent: native public + a fresh sealed final stress set + regression, Docker replay of
        the public cases and a sample of the final set, A5's review. PASS -> algorithms/<slug>/solve.py and
        release/{solve.py, release.json, docker.json}."""
        inc = self.st.get("incumbent")
        if not inc:
            return {"passed": False, "why": "no incumbent"}
        self.release_deadline(grace=grace)
        try:
            return self._release(inc)
        finally:
            self.dev_deadline()

    def _release(self, inc: dict) -> dict:
        ctx, p = self.ctx, self.p
        cand = self.candidate(inc)
        source = engine.compose(cand.solver, cand.strengthening)
        attempt = len(self.st["releases"]) + 1
        folder = Path("release") / "attempts" / str(attempt)
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        gate: list[str] = []
        final = self.final_stress(kit, attempt)  # fresh and sealed: never C2's set, never seen before this C5
        native = engine.evaluate(source, [*p.public, *final, *kit.regression], slug=p.slug, python=ctx.python,
                                 checker=p.checker, workers=ctx.workers, keep=ctx.run_dir / folder / "native")
        ctx.save(str(folder / "native.json"), native.to_dict())
        if not native.all_ok(PUBLIC):
            gate.append("public case failed natively: " + Report(native.of(PUBLIC)).summary()[:400])
        docker, docker_info = None, {"status": "off"}
        if ctx.settings.run.get("docker", False):
            try:
                ready = docker_gate.available(ctx.settings.root)
            except Exception as error:
                ready = False
                docker_info = {"status": "unavailable", "message": f"{type(error).__name__}: {error}"}
            if ready:
                try:
                    sample = docker_gate.pick(final, native, int(ctx.settings.run.get("docker_stress", 2)),
                                              features=self.feature_counts())
                    docker = docker_gate.replay(p, source, [*p.public, *sample], root=ctx.settings.root,
                                                keep=ctx.run_dir / folder / "docker", log=ctx.log)
                    docker = docker_gate.recheck(docker, [*p.public, *sample], python=ctx.python, checker=p.checker)
                    status, problems, stress = docker_gate.verdict(docker)
                    docker_info = {"status": status, "summary": self.visible(docker).summary()[:2000],
                                   "stress": stress}
                    gate += [f"Docker replay failed: {problem}" for problem in problems]
                except Exception as error:
                    docker_info = {"status": "error", "message": f"{type(error).__name__}: {str(error)[:500]}"}
                    gate.append(f"Docker replay could not run: {docker_info['message']}")
            elif docker_info["status"] == "off":
                docker_info = {"status": "unavailable", "message": "Docker or the official images are not available"}
        ctx.save(str(folder / "docker.json"), docker_info | ({"report": docker.to_dict()} if docker else {}))
        deps = self.dependencies(source)
        if deps.get("problem"):
            gate.append(deps["problem"])
        try:
            review = self.review("C5", a5.review_release, p, kit, cand, native, docker, ctx, cases=final,
                                 subject=cand.id, author=cand.origin)
        except BudgetExceeded as error:
            review = Review("C5", HOLD, cand.id, findings=[Finding(f"No release review within budget: {error}", "A5",
                                                                    confirmed=False)])
        passed = review.decision == PASS and not gate
        disclosed = [n for n in (review.evidence.get("disclosed") or []) if isinstance(n, str)]
        if disclosed and final:
            self.disclose(disclosed, pool=final)  # failed final-set cases become regression cases for the repair

        def counts(rows: list) -> dict:
            return {"ok": sum(r.ok for r in rows), "total": len(rows)}

        record = {
            "attempt": attempt, "time": _now(), "phase": self.st.get("phase"), "candidate": cand.id,
            "origin": cand.origin, "method": cand.method, "parent": cand.parent,
            "sha256": hashlib.sha256(source.encode()).hexdigest(), "passed": passed,
            "formulation_version": self.reviewed.version if self.reviewed else None,
            "selected_because": inc.get("why"), "models": {r: self._models(r) for r in ("a1", "a2", "a3", "a4", "a5")},
            "review": review.decision, "review_record": self.last_record,
            "gate": gate, "public": {r.case: (r.objective if r.ok else r.status) for r in native.of(PUBLIC)},
            "public_seconds": {r.case: r.seconds for r in native.of(PUBLIC)},
            "stress": counts(native.of(STRESS)), "regression": counts(native.of(REGRESSION)),
            "final_stress": {"cases": len(final), "witnessed": sum(1 for c in final if (c.expected or {}).get("feasible"))},
            "docker": {"status": docker_info["status"], **({"stress": docker_info["stress"]} if "stress" in docker_info else {})},
            "dependencies": deps,
            "why": "PASS" if passed else "; ".join(gate + [f"A5 {review.decision}: " + "; ".join(
                f.observation[:160] for f in review.findings[:3])])[:1000],
        }
        self.st["releases"].append({k: record[k] for k in ("attempt", "time", "phase", "candidate", "origin", "passed",
                                                           "review", "gate", "docker", "why")})
        if passed:
            target = ctx.settings.algorithms_dir / p.slug / "solve.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(source)
            os.replace(tmp, target)
            (ctx.run_dir / "release").mkdir(parents=True, exist_ok=True)
            (ctx.run_dir / "release" / "solve.py").write_text(source)
            ctx.save("release/release.json", record | {"algorithm": str(target)})
            ctx.save("release/docker.json", docker_info | ({"report": docker.to_dict()} if docker else {}))
            inc["released"] = True
            self.st["release"] = record
            self.event("C5", "released", why=f"{cand.id} ({cand.origin}) -> {target}")
            self.remember("experiments", {"event": "release", "candidate": cand.id, "origin": cand.origin,
                                          "decision": "released", "reason": "C5 PASS",
                                          "public": record["public"]})
        else:
            self.event("C5", "release failed", why=record["why"][:300])
        self.save()
        # The objects are for the caller only (a failed baseline release goes back to A2), never to state.json.
        findings = list(review.findings) + [Finding(observation=g, owner="A2", severity="critical") for g in gate]
        feedback = dict(review.feedback)
        if gate:
            feedback.setdefault("A2", "The exact package failed the release check: " + "; ".join(gate)[:800])
        return record | {"review_obj": replace(review, findings=findings, feedback=feedback,
                                               decision=PASS if passed else REVISE),
                         "report_obj": self.visible(Report(native.results + (docker.results if docker else [])))}

    def feature_counts(self) -> dict[str, int]:
        """Case name -> number of features it exercises (from the coverage measurements)."""
        try:
            rows = json.loads((self.ctx.run_dir / "a5_private" / "coverage-rows.json").read_text())
        except (OSError, ValueError):
            return {}
        return {name: sum(bool(v) for v in (row.get("schema") or {}).values())
                + sum(bool(v) for v in (row.get("detected") or {}).values()) for name, row in rows.items()}

    def final_stress(self, kit: Kit, attempt: int) -> list[Case]:
        """A5's fresh sealed set for this C5 (recorded in state "datasets"; coverage updated)."""
        try:
            final = list(a5.final_stress(self.p, kit, self.ctx, attempt=attempt))
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("C5", "no final stress set", why=f"{type(error).__name__}: {str(error)[:300]}")
            return []
        overlap = {c.name for c in kit.stress} & {c.name for c in final}
        final, dropped = _disjoint([c for c in final if c.name not in overlap], [*self.p.public, *kit.stress, *kit.regression])
        entry = _dataset("A5", f"sealed final stress set of C5 attempt {attempt}", final) | {"attempt": attempt}
        if dropped:
            entry["dropped"] = dropped
        self.st.setdefault("datasets", {}).setdefault("stress_c5", []).append(entry)
        self.save()
        if final:
            self.coverage(final=final)
        return final

    @staticmethod
    def dependencies(source: str) -> dict:
        """Imports of the exact package: open-source packages only, never highspy and ortools together."""
        try:
            from fora import safety

            names = set(safety.imports(source))
            allowed = set(safety.ALLOWED_PACKAGES)
        except Exception as error:
            return {"checked": False, "message": f"{type(error).__name__}: {error}"}
        third = sorted(n for n in names if n not in sys.stdlib_module_names and n != "__future__")
        info = {"checked": True, "imports": third}
        bad = [n for n in third if n not in allowed]
        if bad:
            info["problem"] = f"imports packages outside the image: {bad}"
        elif {"highspy", "ortools"} <= names:
            info["problem"] = "imports both highspy and ortools (cannot load together in the official image)"
        return info


def _sha(path: str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def _dataset(made_by: str, purpose: str, cases: list[Case]) -> dict:
    """A dataset's record in state.json: who made it, what it is for, its cases and their content hashes."""
    return {"made_by": made_by, "purpose": purpose, "cases": [c.name for c in cases],
            "sha256": {c.name: _sha(c.path) for c in cases},
            "witnessed": sum(1 for c in cases if (c.expected or {}).get("feasible") is True)}


def _disjoint(cases: list[Case], others: list[Case]) -> tuple[list[Case], list[str]]:
    """`cases` without any case whose name or content repeats one of `others` or an earlier case."""
    names = {c.name for c in others}
    hashes = {h for h in (_sha(c.path) for c in others) if h}
    kept, dropped = [], []
    for case in cases:
        digest_ = _sha(case.path)
        if case.name in names or (digest_ and digest_ in hashes):
            dropped.append(case.name)
            continue
        kept.append(case)
        names.add(case.name)
        hashes.add(digest_)
    return kept, dropped


def a4_applicable_safe(candidate: Candidate) -> bool:
    try:
        return bool(a4.applicable(candidate))
    except Exception:
        return False


# ---------------------------------------------------------------------------------------- public API


def baseline_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 1-6. Returns the state dict (also saved)."""
    return _Run(problem, ctx).baseline_phase()


def improve_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 7-11, from the saved state of the baseline phase. Returns the state dict."""
    return _Run(problem, ctx).improve_phase()


def release(problem: Problem, ctx: Context, state: dict) -> dict:
    """C5 for the incumbent; on success write algorithms/<slug>/solve.py and runs/.../release/."""
    run = _Run(problem, ctx, state)
    record = run.release(grace=True)
    return {k: v for k, v in record.items() if not k.endswith("_obj")}


# --------------------------------------------------------------------------------------------- CLI


def problem_dir(data_dir: Path, slug: str) -> Path:
    for folder in (data_dir / "problems" / slug, data_dir / slug):
        if (folder / "problem.json").is_file():
            return folder
    raise SystemExit(f"Problem {slug!r} not found under {data_dir} (expected problems/{slug}/problem.json)")


def algorithm_python(root: Path) -> str | None:
    found = sorted(Path(root).glob(".envs/python-3.14-*/venv/bin/python"))
    return str(found[0]) if found else None


def make_logger(slug: str, run_dir: Path):
    lock = threading.Lock()
    path = run_dir / "log.txt"

    def log(message: str) -> None:
        line = f"[{slug}] {time.strftime('%H:%M:%S')} {message}"
        with lock:
            print(line, flush=True)
            with path.open("a") as f:
                f.write(line + "\n")

    return log


def build_context(slug: str, phase: str, *, run_id: str | None = None, data: str | None = None,
                  python: str | None = None, sets: list[str] | None = None) -> tuple[Problem, Context]:
    settings = config.load(overrides=parse_sets(sets))
    data_dir = Path(data).resolve() if data else settings.data_dir
    problem = problem_loader.load(problem_dir(data_dir, slug))
    if run_id is None and phase == "improve":
        run_id = latest_run(settings.runs_dir, problem.slug)
        if run_id is None:
            raise SystemExit(f"No baseline run of {problem.slug} under {settings.runs_dir}; pass --run-id")
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = settings.runs_dir / problem.slug / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(run_dir) or new_state(problem.slug, run_id)
    clock = state.setdefault("clock", {})
    clock["budget_s"] = 60.0 * float(settings.budget.get("compute_minutes", 100))
    clock.setdefault("spent_s", 0.0)
    deadline = time.time() + max(0.0, clock["budget_s"] - float(clock["spent_s"] or 0.0))
    clock["deadline"] = round(deadline, 3)
    budget = Budget(dict(settings.budget.get("calls", {})), deadline)
    budget.used = {k: int(v) for k, v in (state.get("calls_used") or {}).items()}
    save_state(run_dir, state)
    python = python or algorithm_python(settings.root)
    if not python:
        raise SystemExit("No algorithm environment (.envs/python-3.14-*/venv/bin/python): run `python -m fora.run` "
                         "once or pass --python")
    log = make_logger(problem.slug, run_dir)
    try:
        from fora.memory import Memory

        memory = Memory(settings.state_dir)
    except Exception as error:
        memory = None
        log(f"research memory unavailable: {type(error).__name__}: {error}")
    ctx = Context(run_dir=run_dir, settings=settings, python=python, budget=budget, memory=memory, log=log,
                  workers=int(settings.run.get("workers", 2)))
    return problem, ctx


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.coordinator", description=__doc__.split("\n")[0])
    parser.add_argument("slug")
    parser.add_argument("--phase", choices=("baseline", "improve"), default="baseline")
    parser.add_argument("--run-id")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    parser.add_argument("--python", help="the algorithm environment's interpreter")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args(argv)
    problem, ctx = build_context(args.slug, args.phase, run_id=args.run_id, data=args.data, python=args.python,
                                 sets=args.set)
    ctx.log(f"{args.phase} phase, run {ctx.run_dir.name}, {ctx.budget.remaining_s() / 60:.1f} min of budget left")
    state = baseline_phase(problem, ctx) if args.phase == "baseline" else improve_phase(problem, ctx)
    inc = state.get("incumbent") or {}
    ctx.log(f"done: status {state.get('status')}, incumbent {inc.get('id')} ({inc.get('origin')}), "
            f"released {bool(inc.get('released'))}" + (f", unresolved: {state['unresolved']}" if state.get("unresolved") else ""))


if __name__ == "__main__":
    main()
