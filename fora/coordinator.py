"""Coordinator (architecture sections 1, 2, 7, 8): schedules the agents, manages retries and budgets,
preserves the best verified solver (the incumbent) and records every decision. Owner: COORD agent.

Run as `starter/.venv/bin/python -m fora.coordinator <slug> --phase baseline|improve [--run-id ID]
[--data DIR] [--python ALGO_PY] [--set section.key=value ...]`.
State persists in runs/<slug>/<run id>/state.json between phases.

Baseline phase (secure a verified baseline for as many problems as possible first):
  1. In parallel: A1 formulates (consulting memory); A5 prepares its independent kit; A6 builds the TRAIN and
     VALIDATION datasets ([data] gate > 0). Up to `gate` witnessed TRAIN cases with every optional feature
     active form A2's feasibility gate (improvement 6): A2 must answer them feasibly before C1, and they run
     at C1 and C2 as well. The scale ladder (P1-b, scale_train) adds TRAIN cases at representative sizes (the size
     axis's medium and large tiers, the registry regression cases' sizes); the largest joins the gate.
  2. C0: A5 reviews the formulation; REVISE -> A1 revises (<= budget formulation_revisions).
  3. A2 builds the first runnable candidate for the top-ranked method.
  4. C1: run the first public case + A5's tiny cases; A5's first-run report goes to both A1 and A2.
     Model defect -> A1 revises, then A2 rebuilds; code defect -> A2 repairs; both -> model first.
  5. C2: all public, tiny, regression and stress cases, time and memory. PASS -> freeze the baseline as
     the incumbent. Disclosed stress failures become regression tests and are replaced (a5.disclose).
     The same failure repeated (same_failure_limit) -> back to the reviewed model or the next method. Every
     evaluated candidate adds an entry to the failure history (fora.lessons, P1-c): a fresh build, a method switch,
     A1's revision and a later run of the same problem see what earlier attempts tried and how they failed.
     Unchanged evidence is not produced twice (fora.evidence, P2): a case result of the exact same bytes, input,
     limit and checker is reused at C1/C2 (and across a paired run's tracks and final step), and A5's previous REVISE
     is reused for a candidate whose failures are identical.
  6. C5 release of the baseline (algorithms/<slug>/solve.py), so a verified solver exists early.
  6a. Feasibility-repair line (P1-a; feasibility_trigger): with no eligible incumbent and a known-feasible blocking
     regression case failed by [repair] defeated_by distinct solvers (registry failed_by, the fallback designation,
     the failure history), the line runs before the first build, when a method's same failure repeats on blocking
     cases (instead of its fresh rebuild) and after each method: A2 repairs the strongest available solver (the
     registry's fallback designation or this run's best candidate by the fallback criteria) until every public,
     tiny, known-feasible regression and gate case passes, then the normal C2, freeze and release.
Improve phase:
  7. A6 (fora/agents/a6_adversary.py): feature analysis, TRAIN and VALIDATION cases from its knob-based
     generator (reused when the baseline phase made them), then the adversarial loop against the incumbent
     (defeats join TRAIN, fresh twins join VALIDATION). Datasets checked disjoint and recorded (state
     "datasets"); coverage report (coverage.json).
  7b. Failure-driven repair (improvement 14): A6 defeats with a planted witness whose failure is a
     feasibility failure (empty, infeasible, crash, timeout) become BLOCKING regression cases
     ([data.adversary] block). When the incumbent fails a blocking regression case (A6 defeats, A5's
     reproduced witnesses, disclosed stress failures), the counterexamples go back to their author (A4 when
     the failure disappears without its module, A3 when the frozen baseline passes them, else A1/A2 as A5's
     C2 review attributes) through the C1/C2 loop of steps 3-6, until resolved or the budget is spent; a
     repaired candidate becomes the new baseline and incumbent only after C2 and C5 (state "repairs").
     Fixed references = the frozen baseline's objectives.
  8. A3 and A4 start separate searches from the same frozen baseline, in parallel (A4 only if applicable;
     else its budget goes to A3). A4's best module is certified; A5 reviews each family's argument.
  9. Four-way comparison on identical cases, seeds and limits, from a clean state: B, H, C, HC (A2
     checks compatibility; incompatible combinations are skipped with the reason).
 10. Choose (fora.selection): a progressive head-to-head against the incumbent (screen at reduced limits,
     then full limits with the sealed C2 set and reruns); feasibility gates first (public, sealed,
     known-feasible cases in every run, runtime margin), then the weighted mean gain above the threshold and
     the run-to-run noise, no large per-case drop; ranking by mean, worst case, margin; A5 reviews the
     proposed winner (C3/C4). A rejected candidate never overwrites the incumbent. Record why.
 11. C5 release: clean rerun of the exact package on the public cases and a FRESH sealed final stress set
     (never C2's), Docker replay of the public cases plus a sample of that set, dependency check. Failure ->
     revert to the last verified version. A pass enters the release ledger (fora.release); it replaces the
     published version only after winning a head-to-head against it, and is rolled back when the post-release
     check of the submitted file fails.
Stopping: deadline near -> stop generating and verify the incumbent. A problem never ends unresolved (decision 3,
fora.fallback): when nothing is eligible at the end of a phase, the guaranteed chain (_Run.ensure_solver, _Run.rescue)
rolls back to an earlier eligible release, else ranks every available solver (this run's candidates, every record of
the registry, suspended ones included) by the fallback criteria and designates the best in the registry ("fallback"
when it passes every public case, flagged, with its unresolved failures); when none passes the public cases it keeps
working until the deadline (A2's feasible construction from the reviewed formulation, repaired with the failing public
cases), within the reserved [fallback] window, and as a last resort designates the best candidate anyway
("last-resort", flagged loudly). Only a problem for which no model ever produced code ends with "no-solver".

Time: one wall-clock budget per problem (budget.compute_minutes) spans both phases. Only time spent inside
a phase counts (state.json "clock"). When A3 stops early with budget left, fora.plateau decides: restart,
restart on harder training cases, or stop (recorded). Development stages stop `final_testing_minutes` before the deadline so C5 always has
its reserve; the search stage also leaves room for the four-way comparison.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import tomllib
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from fora import (changes, combined, config, coverage, docker_gate, engine, evidence, evolve_store,
                  fallback as fallbacks, feasibility, instances, lessons, lineage, plateau, registry, selection, suites,
                  tracks)
from fora import evidence as evidence_reuse  # the P2 evidence store, by a name no local `evidence` ranking dict shadows
from fora import problem as problem_loader
from fora import recompute
from fora import release as releases
from fora import required as required_list
from fora import round as rounds
from fora import ablation as ablations
from fora import alns
from fora import hybrid as hybrids
from fora import strategy as strategies
from fora import track_lines
from fora import wrappers
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_audit
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, CRASH, HOLD, INVALID_JSON, MEMORY, NO_OUTPUT, PASS, PUBLIC,
                        REGRESSION, REVISE, STRESS, TIMEOUT, TINY, TOO_LARGE, TRAIN, VALIDATION, Budget, BudgetExceeded,
                        Candidate, Case, Context, Finding, Formulation, Kit, Method, Problem, Report, Review, digest,
                        fully_checked)

STATE = "state.json"
KIT = "a5_private/coordinator-kit.json"  # the coordinator's copy of A5's kit (holds the private stress cases)
FORMULATION = "formulation.json"  # the latest reviewed formulation
MISSING = frozenset({CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE})  # no usable output
REVIEW_TRIES = 2
SEARCH_MIN_S = 120  # a search window shorter than this is not worth starting
DECISION_ALLOWANCE_S = 600  # certification, integration and reviews after the searches
AUDIT_DEFAULT = "hold"  # [paired] audit: a confirmed defect in A5's tests holds the track's nominees until corrected
# Knob levels of the harder TRAIN cases made after a flat A3 search (fora.toml [plateau] harder overrides). No size
# cap (decision 4): a level may exceed 1 (beyond the generator's SIZE_MAX), and generators must honour any size.
# [repair] (fora.toml): the failure history (reviewer item P1-c). history_runs: earlier run folders of the same
# problem and registry key whose failure history a new run reads (0: this run's own history only).
# Evidence reuse (P2): reuse_evidence reuses a stored case result of the exact same solver bytes, input bytes, time
# limit, checker and interpreter (fora.evidence) at C1, C2, the repair checks and the guaranteed chain; reuse_reviews
# reuses A5's previous C1/C2 REVISE for a candidate whose failures are identical to the reviewed one's.
# Feasibility-repair line (P1-a): feasibility turns it on; it starts when the problem has no eligible incumbent and one
# known-feasible blocking regression case was failed by at least defeated_by DISTINCT solver hashes (the registry's
# failed_by records, the fallback designation's unresolved failures, the failure history); attempts: A2 feasibility
# repairs per line; lines: lines per run (each from a seed no earlier line used); seed_records: registry parents
# measured as seeds (plan task 2); retries: re-measurements of a line case without a measurement (plan task 4).
REPAIR = {"history_runs": 6, "reuse_evidence": True, "reuse_reviews": True, "feasibility": True, "defeated_by": 2,
          "attempts": 4, "lines": 2, "seed_records": 4, "retries": 2}
HARDER = [{"size": 0.75, "density": 0.8, "tightness": 0.95, "hardness": 0.9, "features": "all"},
          {"size": 0.9, "density": 0.6, "tightness": 0.85, "hardness": 0.8, "features": "all"}]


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
        "hypotheses": [], "unresolved": [], "counters": {}, "history": [], "gate": [], "repairs": [],
        "decisions": [], "suspended": [],
        "suites": {"open": {}, "draws": {}, "log": []},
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


def _proof_of(review: Review, record: str) -> dict:
    """A C4 review of an A4 family's general proof: accepted only on PASS with the proof's assumptions checked (A5's
    structured verdict "sound", "covered" true, no gaps). Issue 15: a PASS without that verdict is not a proof."""
    verdict = (review.evidence or {}).get("verdict") if isinstance(review.evidence, dict) else None
    verdict = verdict if isinstance(verdict, dict) else {}
    checked = verdict.get("verdict") == "sound" and verdict.get("covered") is True and not verdict.get("gaps")
    return {"kind": "general proof (reviewed)", "review": record, "decision": review.decision,
            "accepted": review.decision == PASS and checked, "verdict": verdict.get("verdict"),
            "assumptions": list(verdict.get("assumptions") or []) or list(review.untested or []),
            "covered": verdict.get("covered") if verdict else None, "gaps": list(verdict.get("gaps") or [])}


class PoolLedger:
    """The accounting of a fallback pool (plan task 5): every hash considered is included once (by exact SHA-256), a
    duplicate alias of an included hash, or excluded with the reason (beyond the predeclared [fallback] contenders
    limit of its source, unreadable). close(ledger) returns the included entries and fills `ledger`: {"limits":
    {"contenders": n}, "included": [{"name", "sha256", "source"}], "aliases": [{"name", "sha256", "source", "of"}],
    "excluded": [{"name", "sha256", "source", "why"}]}; a hash excluded in one source and included from another is an
    alias, and one excluded twice is listed once."""

    def __init__(self, limit: int):
        self.limit = limit
        self.out: list[dict] = []
        self.included: dict[str, str] = {}  # sha256 -> the included name
        self.aliases: list[dict] = []
        self.excluded: list[dict] = []
        self.caps: dict[str, int | None] = {}
        self.taken: dict[str, int] = {}

    def source(self, name: str, *, limit: int | None = -1) -> str:
        """A source of contenders, capped at the [fallback] contenders limit (`limit=None`: uncapped)."""
        self.caps[name] = self.limit if limit == -1 else limit
        self.taken.setdefault(name, 0)
        return name

    def known(self, sha: str) -> bool:
        return sha in self.included

    def full(self, source: str) -> bool:
        cap = self.caps.get(source)
        return cap is not None and self.taken.get(source, 0) >= cap

    def offer(self, source: str, item: dict) -> bool:
        """Include `item` (it needs "text" then), or record it as a duplicate alias or beyond its source's limit."""
        sha = item["sha256"]
        row = {"name": item.get("name"), "sha256": sha, "source": item.get("source") or source}
        if sha in self.included:
            self.aliases.append(row | {"of": self.included[sha]})
            return False
        if self.full(source):
            self.excluded.append(row | {"why": f"beyond the [fallback] contenders limit ({self.limit} per source)"})
            return False
        self.included[sha] = item["name"]
        self.taken[source] = self.taken.get(source, 0) + 1
        self.out.append(item)
        return True

    def unreadable(self, name: str, source: str, error, *, sha: str | None = None) -> None:
        why = error if isinstance(error, str) else f"unreadable: {type(error).__name__}: {str(error)[:200]}"
        self.excluded.append({"name": name, "sha256": sha, "source": source, "why": why})

    def close(self, ledger: dict | None) -> list[dict]:
        if ledger is not None:
            aliases, excluded, seen = list(self.aliases), [], set()
            for row in self.excluded:
                sha = row.get("sha256")
                if sha in self.included:
                    aliases.append({k: v for k, v in row.items() if k != "why"} | {"of": self.included[sha]})
                elif sha is None or sha not in seen:
                    seen.add(sha)
                    excluded.append(row)
            ledger.clear()
            ledger.update({"limits": {"contenders": self.limit},
                           "included": [{"name": i["name"], "sha256": i["sha256"], "source": i.get("source")}
                                        for i in self.out], "aliases": aliases, "excluded": excluded})
        return self.out

    @staticmethod
    def add(ledger: dict, item: dict, *, of: str | None = None) -> None:
        """A solver that joined the pool later (a rescue construction): an alias of `of` (or of an included hash
        with the same SHA-256), else included; an earlier exclusion of the same hash becomes an alias of it."""
        sha = item["sha256"]
        row = {"name": item.get("name"), "sha256": sha, "source": item.get("source")}
        included = {i["sha256"]: i["name"] for i in ledger.setdefault("included", [])}
        if of is not None or sha in included:
            ledger.setdefault("aliases", []).append(row | {"of": of or included[sha]})
            return
        ledger["included"].append(row)
        moved = [e for e in ledger.get("excluded") or [] if e.get("sha256") == sha]
        if moved:
            ledger["excluded"] = [e for e in ledger["excluded"] if e.get("sha256") != sha]
            ledger.setdefault("aliases", []).extend({k: v for k, v in e.items() if k != "why"} | {"of": item.get("name")}
                                                    for e in moved)

    @staticmethod
    def of(pool: list[dict]) -> dict:
        """The ledger of a pool given without one: every member included, no limit recorded."""
        return {"limits": None, "included": [{"name": c["name"], "sha256": c["sha256"], "source": c.get("source")}
                                             for c in pool], "aliases": [], "excluded": []}

    @staticmethod
    def compact(ledger: dict | None) -> dict | None:
        """What a registry designation keeps of the ledger: hashes, aliases and exclusions with their reasons."""
        if not ledger:
            return None
        return {"limits": ledger.get("limits"), "included": [i["sha256"] for i in ledger.get("included") or []],
                "aliases": [{"sha256": a["sha256"], "of": a.get("of")} for a in ledger.get("aliases") or []],
                "excluded": [{"sha256": e.get("sha256"), "why": e.get("why")} for e in ledger.get("excluded") or []]}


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
        run_cfg = ctx.settings.run or {}
        if run_cfg.get("paired") and not run_cfg.get("paired_final"):
            # a paired run's track never runs C5 (deferred to the one winner, fora.paired), and the problem's budget
            # plan already reserved C5 and the common comparison before the tracks' window (issue 13): reserving
            # final_testing_minutes again inside the track would take it out of the development window twice
            self.reserve = 0.0
        at = (ctx.settings.run or {}).get("deadline_at")
        if at:  # a paired run's track ends by the problem's one declared budget (fora.paired)
            if ctx.budget.deadline is None or ctx.budget.deadline > float(at):
                ctx.budget.deadline = float(at)
            self.st.setdefault("clock", {})["deadline_at"] = float(at)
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
        self.policy = selection.Policy.from_settings(ctx.settings)
        self.profiles: dict[str, dict] = {}  # variant -> fora.selection.profile() of the last comparison
        self.anchor = None  # (variant, candidate id, sha256 of its composed source) of the last comparison
        self.decision: dict = {}  # fora.selection.head_to_head() of the last comparison
        self._key = None  # the registry key (problem, specification, checker, environment)
        self.extra_repeats = 0  # reruns per contender added when a search leaves time unused
        self.measured: dict[str, float] = {}  # case -> the frozen baseline's seconds in the reference run
        self._suite_store: suites.Store | None = None
        self.final_problem = ""  # why the last C5 final suite was rejected or is short (a hold reason)
        self.pin = self._load_pin()  # a paired run's pinned incumbent (fora.paired; {} otherwise)
        self.compared: dict[str, tuple[Candidate, Report]] = {}  # variant -> what the last nomination measured
        self.exact: dict[str, str] = self._load_exact()  # candidate id -> its exact recorded bytes (a historical
        # version's C5, a registry seed of the feasibility-repair line)
        self.last_seed_search: dict = {}  # the line's last seed search: considered sources and every exclusion
        self.pinned_token: str | None = None  # publish only against this registry token (the comparison's token)
        self.release_token: str | None = None  # task 6: the token read before C5 ran anything (no comparison token)
        self.designation_seen: dict | None = None  # task 6: the registry view a fallback ranking started from
        self.compared_token: tuple | None = None  # (token, own-update record) of the last improve comparison
        self.lines: dict = {}  # a paired run's starting points (paired_parents)
        # Release verification (C5): other kits whose regression cases every release must also pass (the other track
        # of a paired run), the one required list of the current C5 attempt and its record, the authorship recovered
        # for bytes written elsewhere (a paired winner, a historical version), explicit qualification evidence of a
        # first release won elsewhere, and the provenance of bytes generated in another run (fora.submission).
        self.regression_kits: list[tuple[str, Kit]] = []
        self.required: tuple[Case, ...] | None = None
        self.required_record: dict = {}
        self.required_base: tuple | None = None  # a list resolved earlier (the paired comparison's): ids kept (issue 07)
        self.author_models: list[str] | None = None
        self.accepted: changes.Coverage | None = None  # a combined run's finalist: its accepted changes (fora.changes)
        self.qualification: dict | None = None
        # plan task 8: the parent the approval must bind when another record names it (a paired nominee's state entry):
        # (True, parent) set by fora.paired.release_one; None: this run's own record of the candidate, else its file
        self.parent_expected: tuple | None = None
        self.origin: dict | None = None
        # Failure history (P1-c): how each candidate of this process was made ("build", "rebuild", "repair",
        # "revision", "construction", "feasibility repair"), and the inputs' SHA-256 prefixes and sizes by path.
        self.made: dict[str, str] = {}
        self._inputs: dict[tuple, tuple[str, int | None]] = {}
        self._evidence: evidence.Store | None = None  # the problem's evidence store (P2), opened on first use
        self.search_record: dict = {}  # what the last searches() call actually ran (paired line budgets: "search")
        # Plan task 12: A4's decomposition proposals of the last searches() call, and the standalone comparison's
        # admitted decomposition (admit_decomposition); empty with every [strategy] switch off.
        self.proposals: list[dict] = []
        self.decomposition: dict | None = None
        self._work: dict | None = None  # a paired run's planned work (budget.json "work"), read on first use
        # Plan task 10: the run's [strategy] settings, fixed in state.json "strategy" at the first ENABLED use (every
        # later phase and resume uses them; the agents read them from ctx.settings). With every switch off nothing is
        # recorded and nothing changes: the control.
        self.strategy = strategies.freeze(self.st, ctx.settings)
        self.strategy_on = strategies.on(self.strategy)
        if self.strategy_on:
            ctx.settings.extra.setdefault("sections", {})["strategy"] = {k: self.strategy[k] for k in strategies.DEFAULTS}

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

    # ----------------------------------------------------------------- registry (amendment section 5)

    @property
    def checker(self) -> "str | recompute.Judge":
        """Who judges an answer: the published checker's path, else A5's verifiers (fora.recompute)."""
        return recompute.checker_for(self.p, self.ctx)

    @property
    def shared(self) -> bool:
        """Whether this process may update the shared registry's incumbent: never inside a track (its C5 only
        freezes the finalist in the track's own ledger; the cross step is the coordinator's final comparison)."""
        return not getattr(self.ctx.settings, "track", None)

    @property
    def key(self) -> dict:
        if self._key is None:
            self._key = registry.key_of(self.p, self.ctx.settings)
        return self._key

    @property
    def actor(self) -> str:
        """Who changes the registry: this run, by its path under runs/ (unique across runs; "final" alone is not)."""
        return f"coordinator {self.run_key}"

    @staticmethod
    def sha_of(cand: Candidate) -> str:
        return releases.sha256(engine.compose(cand.solver, cand.strengthening))

    def exact_sha(self, cand: Candidate) -> str:
        """The SHA-256 of the bytes this run verifies for `cand`: its exact released bytes when it has them (a
        historical version), else its composition."""
        exact = self.exact.get(cand.id)
        return releases.sha256(exact) if exact else self.sha_of(cand)

    def suspend_hash(self, sha: str, why: str, *, witnesses: list[Case] | None = None, candidate: str | None = None) -> None:
        """A confirmed blocking feasibility failure of these exact bytes: they lose submission eligibility in the
        shared registry for good (a failed repair cannot restore it), the witnesses join its regression suite and
        staged packages containing them are invalidated. Recorded in state "suspended" and the local ledger. Inside
        a track only a hash the registry already holds is suspended there (a track-local hash stays local)."""
        if not self.shared and registry.record(self.ctx.settings, self.key, sha) is None:
            with self.lock:
                self.st.setdefault("suspended", []).append({"time": _now(), "sha256": sha, "candidate": candidate,
                                                            "why": why[:500], "scope": "track"})
            releases.note_suspension(self.ctx.settings, self.p.slug, sha, why)
            self.event("registry", "ineligible (track-local)", why=f"{sha[:12]}: {why[:300]}")
            return
        try:
            view = registry.suspend(self.ctx.settings, self.key, sha, why=why, witnesses=list(witnesses or []),
                                    actor=self.actor)
            releases.note_suspension(self.ctx.settings, self.p.slug, sha, why)
        except Exception as error:  # noqa: BLE001 - recorded; the run's own gates still block the hash
            self.event("registry", "suspension failed", why=f"{type(error).__name__}: {error}")
            return
        with self.lock:
            self.st.setdefault("suspended", []).append({"time": _now(), "sha256": sha, "candidate": candidate,
                                                        "why": why[:500], "witnesses": len(witnesses or []),
                                                        "incumbent_now": view["incumbent"]})
        self.event("registry", "suspended", why=f"{sha[:12]}" + (f" ({candidate})" if candidate else "") + f": {why[:300]}")

    def fallback(self, why: str) -> dict | None:
        """No eligible incumbent in the registry: propose the most recent eligible earlier version, rechecked
        against the current regression suite (registry witnesses and this run's known-feasible regression cases)
        and the public cases; one that fails is suspended, the next is tried. None: unresolved.
        Issue 08: the rollback writes against the token read with the empty incumbent before any replay, advanced only
        by its own suspensions; any other change during a replay (a publication, a regression case, an eligible
        solver) holds it (None; state "comparisons_required")."""
        settings, slug = self.ctx.settings, self.p.slug
        if not self.shared:  # inside a track the shared incumbent is never changed
            return None
        start = registry.view(settings, self.key)
        if start["incumbent"] is not None:
            return None
        # issue 08: the token seen with the empty incumbent, BEFORE any recheck replay, carried into the registry
        # rollback; it advances only by this rollback's own suspension of a failing target (own_update_token)
        token = start["token"]
        # the same required list as this run's C5 (issue 07): every kit's regression cases plus the registry's suite,
        # deduplicated by content; release.recheck runs exactly this list (never rebuilt by name)
        required, record = self.required_set()
        if record["problems"]:
            self.event("registry", "rollback held", why="required regression evidence unavailable: "
                       + "; ".join(record["problems"])[:400])
            return None
        for sha, _info in registry.eligible(settings, self.key):
            try:
                text = registry.solver_bytes(settings, self.key, sha).decode()
                check = releases.recheck(settings, slug, self.p, self.ctx.python, text, required=(required, record),
                                         workers=self.ctx.workers, keep=self.ctx.run_dir / "rollback" / sha[:12])
            except Exception as error:  # noqa: BLE001
                self.event("registry", "fallback recheck failed", why=f"{sha[:12]}: {type(error).__name__}: {error}")
                continue
            if not check["ok"]:
                if check["failed"]:  # issue 21: the exact failed cases (and their captured detail) go with it
                    from fora import failures
                    self.suspend_hash(sha, f"rollback recheck failed on {check['failed'][:10]}", witnesses=failures.witnesses(
                        check, [*self.p.public, *required]))
                    token, own = own_update_token(settings, self.key, token, actor=self.actor, sha=sha)
                    if token is None:  # another writer changed the registry during the replay: its decision stays
                        self.comparison_required("rollback", own["before"], own, sha=sha, why=why)
                        return None
                continue
            try:
                entry = releases.rollback(settings, slug, why=why, to=sha, actor="coordinator", problem=self.p,
                                          recheck=check, token=token)
            except (releases.NoTarget, releases.Conflict) as error:
                moved = registry_changes(settings, self.key, token)
                if moved["changed"]:  # a publication, a regression case or an eligible solver arrived during the
                    self.comparison_required("rollback", token, moved, sha=sha, why=f"{why[:200]}: {error}")  # replay
                    return None
                self.event("registry", "fallback refused", why=str(error)[:300])
                continue
            self.event("registry", "rolled back", why=f"{sha[:12]} ({entry['version']}) rechecked on {check['cases']} "
                       f"case(s) incl. {check['regression']} registry regression case(s) (required list "
                       f"{record['digest'][:12]}, {record['count']} case(s)): {why[:200]}")
            return entry
        reason = f"no eligible released solver: {why[:300]}"
        if reason not in self.st["unresolved"]:
            self.st["unresolved"].append(reason)
        self.event("registry", "no eligible earlier version", why=f"{reason}; the guaranteed chain (fallback) designates "
                   "the best available solver at the end of the phase")
        return None

    def comparison_required(self, operation: str, before: str | None, moved: dict, *, sha: str | None = None,
                            candidate: str | None = None, why: str = "") -> dict:
        """Issue 08: a registry write of `operation` ("publication", "historical re-publication", "rollback") held
        because another writer changed the registry after `before` (the token its comparison or replay saw, advanced
        only by its own updates). The newer decision stays; the next comparison must run on fresh evidence. Recorded
        in state "comparisons_required" (operation, hashes, tokens, the foreign events) and the run's events."""
        entry = {"time": _now(), "operation": operation, "sha256": sha, "candidate": candidate, "before": before,
                 "token": moved.get("token"), "own": list(moved.get("own") or []),
                 "foreign": list(moved.get("foreign") or moved.get("events") or []) or ["the registry token moved"],
                 "why": str(why)[:600]}
        with self.lock:
            self.st.setdefault("comparisons_required", []).append(entry)
        self.event("registry", "new comparison required", why=f"{operation} of {str(sha or '')[:12]} held: "
                   f"{'; '.join(entry['foreign'])[:300]}")
        self.save()
        return entry

    # ----------------------------------------------------------------- the guaranteed solver chain (decision 3)

    @property
    def fallback_settings(self) -> dict:
        """[fallback]: reserve_minutes (the window kept for the chain), contenders (per source: this run's candidates
        and the registry's records), calls (extra A2 calls for feasible constructions), docker (replay the leaders'
        public cases in the official image when it answers)."""
        return {"reserve_minutes": 10.0, "contenders": 4, "calls": 6, "docker": 2} | selection.section(
            self.ctx.settings, "fallback")

    @property
    def rescue_reserve(self) -> float:
        try:
            return 60.0 * max(0.0, float(self.fallback_settings.get("reserve_minutes", 10)))
        except (TypeError, ValueError):
            return 600.0

    def note_candidate(self, cand: Candidate, source: str) -> None:
        """Every runnable candidate an author produced in this run is a fallback contender (state "candidates")."""
        try:
            entry = self.entry(cand, source=source)
        except Exception as error:  # noqa: BLE001 - the record is advisory
            self.ctx.log(f"fallback: could not store {cand.id}: {type(error).__name__}: {error}")
            return
        rows = self.st.setdefault("candidates", [])
        if all(r.get("id") != cand.id for r in rows):
            rows.append({k: entry.get(k) for k in ("id", "origin", "method", "parent", "path", "time")} | {"source": source})
            self.save()

    def needs_solver(self) -> str | None:
        """Why the guaranteed chain must run now (None: a solver is in place for this problem)."""
        if self.shared:
            try:
                view = registry.view(self.ctx.settings, self.key)
            except Exception as error:  # noqa: BLE001
                return f"the registry could not be read ({type(error).__name__}: {error})"
            if view["incumbent"]:
                return None
            done = self.st.get("fallback") or {}
            if view["fallback"] and done.get("sha256") == view["fallback"] and done.get("tier") == fallbacks.FALLBACK \
                    and done.get("pool") == self.pool_signature():
                return None
            return "no eligible incumbent in the registry"
        inc = self.st.get("incumbent") or {}
        if inc and (inc.get("released") or inc.get("deferred")):
            return None
        if (self.st.get("fallback") or {}).get("tier") == fallbacks.FALLBACK:
            return None
        return "no verified and released finalist in this track"

    def ensure_solver(self) -> None:
        """End of a phase: run the guaranteed chain when nothing is in place (never fatal)."""
        why = self.needs_solver()
        if why is None:
            return
        try:
            self.rescue(why)
        except Exception as error:  # noqa: BLE001 - the chain must never crash the phase; recorded
            self.event("fallback", "chain failed", why=f"{type(error).__name__}: {error}",
                       trace=traceback.format_exc()[-3000:])

    def pool(self, ledger: dict | None = None) -> list[dict]:
        """Fallback contenders, deduplicated by exact SHA-256: this run's incumbent, baseline, verified versions,
        designated fallback, held candidates and every runnable candidate (newest first, at most [fallback]
        contenders), then the registry's records of the key, suspended ones included (shared runs only, newest
        first, at most [fallback] contenders). Each: {"name", "sha256", "text", "candidate", "origin", "source"}.
        `ledger` (plan task 5): filled with the accounting of every hash considered (PoolLedger.close)."""
        book = PoolLedger(max(1, int(self.fallback_settings.get("contenders", 4))))
        entries = [self.st.get("incumbent"), self.st.get("baseline"), *reversed(self.st.get("verified") or []),
                   (self.st.get("fallback") or {}).get("entry"), *reversed(self.st.get("held") or []),
                   *reversed(self.st.get("candidates") or [])]
        local = book.source("run")
        for entry in entries:
            if not entry or not entry.get("path"):
                continue
            try:
                cand = self.candidate(entry)
            except (OSError, ValueError, KeyError, TypeError) as error:
                book.unreadable(str(entry.get("id") or entry.get("path")), "run", error)
                continue
            text = engine.compose(cand.solver, cand.strengthening)
            book.offer(local, {"name": cand.id, "sha256": releases.sha256(text), "text": text, "candidate": cand.id,
                               "origin": cand.origin, "method": cand.method, "source": "run", "_cand": cand})
        if self.shared:
            self.registry_pool(book)
        return book.close(ledger)

    def registry_pool(self, book: "PoolLedger") -> None:
        """The registry's records of the key (suspended ones included, newest first) offered to a pool, at most
        [fallback] contenders."""
        group = book.source("registry")
        for sha in registry.records(self.ctx.settings, self.key):
            name = f"r-{sha[:12]}"
            if book.known(sha) or book.full(group):  # a duplicate alias, or beyond the limit: recorded, never read
                book.offer(group, {"name": name, "sha256": sha, "source": "registry"})
                continue
            try:
                text = registry.solver_bytes(self.ctx.settings, self.key, sha).decode()
            except (OSError, UnicodeDecodeError, registry.Refused) as error:
                book.unreadable(name, "registry", error, sha=sha)
                continue
            info = (registry.record(self.ctx.settings, self.key, sha) or {}).get("info") or {}
            book.offer(group, {"name": name, "sha256": sha, "text": text, "candidate": info.get("candidate"),
                               "origin": info.get("origin"), "method": info.get("method"), "source": "registry"})

    def external_pool(self, folders: list[Path], extra: list[dict] = (), ledger: dict | None = None) -> list[dict]:
        """Fallback contenders of a step that owns no development of its own (the cross step, a paired run's
        finalize): `extra` first (its contenders), then each run folder's designated fallback, incumbent, baseline,
        verified, held and runnable candidates (at most [fallback] contenders per folder), then the registry's records
        of the key, suspended ones included; deduplicated by exact SHA-256. `ledger` (plan task 5): filled with the
        accounting of every hash considered: included, a duplicate alias of an included one, or excluded with the
        reason (beyond the predeclared [fallback] contenders limit, unreadable)."""
        book = PoolLedger(max(1, int(self.fallback_settings.get("contenders", 4))))
        given = book.source("extra", limit=None)  # the step's own contenders: every one of them
        for item in extra:
            if item.get("sha256"):
                book.offer(given, item)
            else:
                book.unreadable(str(item.get("name")), str(item.get("source") or "extra"), "no SHA-256")
        for folder in folders:
            state = load_state(folder)
            entries = [(state.get("fallback") or {}).get("entry"), state.get("incumbent"), state.get("baseline"),
                       *reversed(state.get("verified") or []), *reversed(state.get("held") or []),
                       *reversed(state.get("candidates") or [])]
            group = book.source(f"run {Path(folder).name}")
            for entry in entries:
                if not entry or not entry.get("path"):
                    continue
                try:
                    cand = Candidate.from_dict(json.loads((Path(folder) / entry["path"]).read_text()))
                except (OSError, ValueError, KeyError, TypeError) as error:
                    book.unreadable(f"{Path(folder).name}/{entry.get('id') or entry['path']}",
                                    f"run {Path(folder).name}", error)
                    continue
                text = engine.compose(cand.solver, cand.strengthening)
                book.offer(group, {"name": f"{Path(folder).name}/{cand.id}", "sha256": releases.sha256(text),
                                   "text": text, "candidate": cand.id, "origin": cand.origin, "method": cand.method,
                                   "source": f"run {Path(folder).name}", "_cand": cand})
        self.registry_pool(book)
        return book.close(ledger)

    def reusable(self, ranked: list[dict], items: dict[str, dict]) -> str | None:
        """Why a decision's fallback ranking can NOT stand in for the pool (None: it can). Plan task 5: only when it
        ranks every pool member, under the same bytes, in ONE recorded measurement (its rows share one
        evidence_signature: cases, limits, seeds, retries, protocol) with complete evidence, and only for the registry
        evidence that measurement saw: every known-feasible regression case the registry holds NOW must be among the
        cases it ran (unmeasured_regressions; a case another worktree added after the comparison means measuring the
        pool again, never designating from rows that never ran it)."""
        names = {r["name"] for r in ranked}
        unranked = sorted(set(items) - names)
        if unranked:
            return (f"the decision ranked {len(names & set(items))} of {len(items)} pool member(s); unranked: "
                    f"{unranked[:8]}")
        wrong = sorted(r["name"] for r in ranked if not r.get("sha256") or
                       r["sha256"] != items[r["name"]]["sha256"] or
                       r["sha256"] != releases.sha256(items[r["name"]]["text"]))
        if wrong:
            return f"different bytes under the pool's names: {wrong[:8]}"
        signatures = {r.get("evidence_signature") for r in ranked}
        if None in signatures or "" in signatures:
            return ("no recorded measurement: a row carries no evidence signature (its cases, limits, seeds, retries "
                    "and protocol cannot be matched)")
        if len(signatures) > 1:
            return f"the rows come from {len(signatures)} different measurements"
        partial = sorted(r["name"] for r in ranked if r.get("incomplete"))
        if partial:
            return f"incomplete measurement of {partial[:8]}"
        missing = self.unmeasured_regressions(ranked)
        if missing:
            return (f"its measurement never ran the registry's regression case(s) {missing[:8]} (added since, or "
                    "outside its cases): it is not valid for the registry as it is now")
        # Agreement among old rows says nothing about a tighter limit or changed witness in the current suite.
        required, record = self.required_set()
        if record.get("problems"):
            return "the required regression evidence changed or is incomplete"
        current = fallbacks.gate_signature([*self.p.public, *required], self.policy, protocol_digest(self.ctx.settings))
        if any(r.get("gate_signature") != current for r in ranked):
            return "the measured public or required cases, limits, witnesses or comparison protocol cannot be matched"
        return None

    def unmeasured_regressions(self, ranked: list[dict]) -> list[str]:
        """The registry's current known-feasible regression rows (not known infeasible) that some ranked row has no
        outcome on: matched by canonical input against the row's per-case "outcomes" (fora.fallback.row_of), by name
        only for an outcome that names no input. Empty for a run that does not answer to the shared registry."""
        if not self.shared:
            return []
        try:
            rows = registry.regression_rows(self.ctx.settings, self.key)
        except Exception:  # noqa: BLE001 - an unreadable index: nothing is known to be missing here (C5 refuses it)
            return []
        missing = set()
        for ranked_row in ranked:
            outcomes = [o for o in ranked_row.get("outcomes") or [] if isinstance(o, dict)]
            inputs = {o["input"] for o in outcomes if o.get("input")}
            names = {str(o.get("case")) for o in outcomes if not o.get("input")}
            for row in rows:
                if (row.get("expected") or {}).get("feasible") is False or row.get("canonical") in inputs:
                    continue
                if {str(n) for n in (row.get("name"), row.get("source"), *(row.get("aliases") or [])) if n} & names:
                    continue
                missing.add(str(row.get("name")))
        return sorted(missing)

    def chain(self, pool: list[dict], why: str, *, ranked: list[dict] | None = None,
              notes: dict[str, str] | None = None, validation=None, ledger: dict | None = None,
              construct: bool = False) -> dict:
        """The guaranteed chain of a step without development (cross step, paired finalize): rank `pool` and designate
        the best. Constructions belong to the tracks' own chains; a combined run's team has none, so its final step
        asks for them here (`construct`: rescue() on this pool, unless the reused ranking has a solver that passes).

        Every solver the designation compares is measured under IDENTICAL conditions, never rows from different
        places mixed in one ranking. `ranked`, a decision's fallback ranking (every row measured in that one
        comparison: the same public cases, gates, required regressions and validation suites, limits and retries), is
        used only when it matches the pool (reusable: every member, the same bytes, one recorded measurement, complete
        evidence), and then gets the same Docker replay of its leaders as any other ranking. A decision ranks only the
        contenders it compared, so whenever the pool holds more (the tracks' designated fallbacks, incumbents,
        baselines and candidates, the registry's records) the WHOLE pool, the decision's contenders included, is
        measured again together (rank_pool: public cases, the regression cases, the `validation` cases when the time
        left holds them, blocking feasibility failures, Q, the leaders' Docker replay): a contender the decision
        ranked first is never designated over a better solver it never saw (the Wang run of 22 December ranked only an
        archived candidate with 4 blocking failures and no Docker replay, while both tracks held fallbacks with 2).
        `validation`: fallback_cases' supplier of fresh scored cases (fora.paired: drawn from a track's generator;
        without it the pool is ranked on public and regression cases alone, for every member alike). `notes`: sha256
        -> a note carried into the designation's "why" when that solver is chosen (fora.paired: a quality regression
        against a suspended incumbent). `ledger`: the pool's accounting (external_pool), kept with the designation."""
        texts = {c["name"]: c["text"] for c in pool}
        cands = {c["name"]: c["_cand"] for c in pool if c.get("_cand") is not None}
        items = {c["name"]: c for c in pool}
        reuse = {"offered": len(ranked or []), "pool": len(items), "why": "no decision ranking offered"}
        # task 6: the designation is written only against the registry this ranking starts from (designate)
        self.designation_seen = registry.view(self.ctx.settings, self.key) if self.shared else None
        if ranked:
            ranked = [dict(r, source=items[r["name"]].get("source"),
                           candidate=items[r["name"]].get("candidate"), origin=items[r["name"]].get("origin"))
                      for r in ranked if r["name"] in items]
            refused = self.reusable(ranked, items)
            if refused:  # its rows are not comparable with a measurement of the whole pool: measured again together
                self.event("fallback", "ranking the whole pool", why=f"{refused}; every member is measured again on "
                           "the same cases")
                reuse["why"] = refused
                ranked = None
            else:
                reuse["why"] = "reused: the decision measured every pool member together, completely"
                ranked = self.docker_public(ranked, texts, skip=set())
        if construct and not (ranked and ranked[0]["tier"] == fallbacks.FALLBACK):
            return self.rescue(why, pool=pool, notes=notes, validation=validation, ledger=ledger)
        if not ranked:
            ranked = self.rank_pool(pool, scored=validation is not None, validation=validation) if pool else []
        return self.designate(ranked, texts, cands, why, notes=notes, ledger=ledger or PoolLedger.of(pool),
                              reuse=reuse)

    def pool_signature(self) -> str:
        try:
            return digest(",".join(sorted(c["sha256"] for c in self.pool())))
        except Exception:  # noqa: BLE001
            return ""

    def fallback_cases(self, *, scored: bool, validation=None) -> tuple[list[Case], set[str]]:
        """The fallback ranking's evidence: every public case, the regression cases and, with `scored`, a fresh frozen
        pair of validation suites (criterion 3). Regression cases: with other kits to answer to (a paired finalize: both
        tracks' kits, self.regression_kits), the ONE required list (required_set: both kits and the registry's suite,
        by content, the comparison's ids kept), less the cases known infeasible, exactly as the comparison's gates ran
        them; a shared run also deduplicates its kit with the registry under the strictest limits. `validation`: a callable that
        supplies the scored cases instead of this run's own A5 draw (fora.paired: fresh suites from a track's
        generator, the final step having none of its own), called only when `scored` holds."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        regression = None
        if self.regression_kits or self.shared:
            try:
                required, record = self.required_set()
                if record.get("problems") and self.required_base is not None:
                    # A change can invalidate the earlier comparison. Rebuild limits from both kits and the
                    # registry for this new fallback measurement instead of running the obsolete frozen limit.
                    required, record = required_regressions(self.p, self.ctx.settings,
                                                            [("kit", kit), *self.regression_kits],
                                                            reserved={c.name for c in self.p.public})
                if record.get("problems"):
                    self.ctx.log(f"fallback: incomplete regression evidence: {record['problems'][:3]}")
                regression = [c for c in required if (c.expected or {}).get("feasible") is not False]
            except Exception as error:  # noqa: BLE001 - the kit's and the registry's cases below
                self.ctx.log(f"fallback: required regression list unavailable: {type(error).__name__}: {error}")
        if regression is None:
            regression = [c for c in kit.regression if feasibility.known_feasible(c)]
            if self.shared:
                names = {c.name for c in regression}
                regression += [c for c in registry.regression_cases(self.ctx.settings, self.key) if c.name not in names]
        found = []
        if scored:
            try:
                found = list(validation() if validation is not None
                             else self.validation_cases(purpose="the fallback ranking (decision 3)"))
            except Exception as error:  # noqa: BLE001 - criterion 3 is then unmeasured (time or generator)
                self.ctx.log(f"fallback: no validation suites: {type(error).__name__}: {error}")
        cases = self.labelled([*self.p.public, *regression, *found])
        return cases, {c.name for c in found if c.kind in suites.SCORED_KINDS}

    # The fallback ranking keeps its evidence open while the chain adds solvers (rescue: A2's constructions), so every
    # row it ranks was measured under identical conditions: the same public, regression and validation cases, the
    # same limits and retries, the same Docker replay of the leaders. Rows measured elsewhere (a comparison's
    # decision, another ranking's suites) are never mixed into it.

    def fallback_evidence(self, pool: list[dict], *, scored: bool = True, validation=None) -> dict:
        """Open a fallback ranking: fix its cases once (fallback_cases; validation only when the time left holds it for
        the whole pool) and measure `pool` on them (fallback_measure). Returns the evidence: {"cases", "sealed",
        "plan", "policy", "texts", "entries", "runs", "observed", "profiles", "rows", "docker" (replayed names),
        "signature" (fora.fallback.evidence_signature: the cases, limits, retries and protocol every row shares),
        "minimum" (the scored cases a quality comparison needs: the configured [selection] minimums), "incomplete"
        ([round, case] of each measurement still missing after the retries, selection.measure)}."""
        base, _ = self.fallback_cases(scored=False)
        per_contender = self.estimate(base)
        try:
            self.need("fallback ranking", per_contender * max(1, len(pool)) * 2.5)
        except BudgetExceeded:
            scored = False
        cases, sealed = self.fallback_cases(scored=scored, validation=validation)
        policy = replace(self.policy, min_ordinary=0, min_adversarial=0, matched=combined.enabled(self.ctx.settings))
        try:
            protocol = protocol_digest(self.ctx.settings)
        except Exception:  # noqa: BLE001 - the policy record below still identifies the rule
            protocol = None
        evidence = {"cases": cases, "sealed": sealed, "plan": selection.plan(cases, policy), "policy": policy,
                    "texts": {}, "entries": [], "runs": {}, "observed": {}, "profiles": {}, "rows": [], "docker": set(),
                    "signature": fallbacks.evidence_signature(cases, {"policy": policy.record(), "rounds": 0,
                                                                      "label": "fallback", "protocol": protocol}),
                    "minimum": {selection.ORDINARY: self.policy.min_ordinary,
                                selection.ADVERSARIAL: self.policy.min_adversarial}, "incomplete": []}
        self.fallback_measure(evidence, pool)
        return evidence

    def fallback_measure(self, evidence: dict, entries: list[dict]) -> list[dict]:
        """Measure more solvers on an open fallback ranking's OWN cases (the same public, regression and validation
        cases, limits and retries as every row already in it) and add their rows; a name already measured is not
        measured again, and neither are bytes already measured under another name (one row per SHA-256: the name is
        recorded in evidence "aliases" -> the measured name, so every observation of those bytes stays on one row and
        a luckier rerun can never hide a failure measured on them). A measurement still missing after the retries
        (under the same conditions, selection.measure)
        stays on its row: "incomplete", "unknown", Q withheld (plan task 5). Returns the new rows."""
        by_sha = evidence.setdefault("by_sha", {})
        aliases = evidence.setdefault("aliases", {})
        new = []
        for e in entries:
            if e["name"] in evidence["texts"] or e["name"] in aliases:
                continue
            if e["sha256"] in by_sha:  # the same bytes under another name: an alias, never a second row
                aliases[e["name"]] = by_sha[e["sha256"]]
                continue
            by_sha[e["sha256"]] = e["name"]
            new.append(e)
        if not new:
            return []
        texts = evidence["texts"]
        texts.update({e["name"]: e["text"] for e in new})
        cases, sealed, plan, policy = evidence["cases"], evidence["sealed"], evidence["plan"], evidence["policy"]

        def measure(name: str, batch: list[Case], label: str, seed: int | None) -> Report:
            # P2: the same bytes measured on the same inputs before (a track's C1/C2, the other track's chain, an
            # earlier ranking) are not run again; the reused rows and their origin are written beside the outputs
            keep = self.ctx.run_dir / "fallback" / name / label

            def run(todo: list[Case]) -> Report:
                return engine.evaluate(texts[name], todo, slug=self.p.slug, python=self.ctx.python,
                                       checker=self.checker, workers=self.ctx.workers, keep=keep)

            store = self.evidence_store()
            stale = len(store.stale) if store is not None else 0
            # the ranking runs each text as recorded (unseeded, whatever `seed` says): seed None is what runs
            report, reused = evidence_reuse.evaluate(texts[name], batch, store=store, run=run, keep=keep, seed=None,
                                               origin={"run": self.run_key, "candidate": name, "time": _now(),
                                                       "label": f"fallback-{label}", "report": str(keep.relative_to(
                                                           self.ctx.run_dir))})
            self.refreshed(store, stale, f"fallback-{label}", name)
            if reused:
                keep.mkdir(parents=True, exist_ok=True)
                (keep / "reused.json").write_text(json.dumps(reused, indent=1, default=str))
                self.ctx.log(f"fallback-{name}-{label}: {len(reused)} result(s) of the same bytes reused")
            self.exposed(batch, report, label=f"fallback-{name}-{label}", candidate=name)
            return report

        measured = selection.measure([e["name"] for e in new], cases, [], measure, rounds=0, retries=policy.retries,
                                     label="fallback")
        known = selection.required_feasible(cases)
        evidence.setdefault("incomplete", []).extend(measured["incomplete"])
        rows = []
        for e in new:
            n = e["name"]
            evidence["runs"][n], evidence["observed"][n] = measured["runs"][n], measured["observed"][n]
            evidence["profiles"][n] = selection.profile(measured["runs"][n], cases, plan, self.p.direction, policy,
                                                        observed=measured["observed"][n])
            row = fallbacks.row_of(n, measured["observed"][n], cases, direction=self.p.direction,
                                   profile=evidence["profiles"][n], known_feasible=known, sealed=sealed,
                                   sha256=e["sha256"], minimum=evidence.get("minimum"))
            rows.append(row | {"source": e.get("source"), "candidate": e.get("candidate"), "origin": e.get("origin"),
                               "evidence_signature": evidence.get("signature")})
        evidence["entries"] += new
        evidence["rows"] += rows
        if policy.matched:
            from fora import transfer
            # Appending a rescue candidate can strengthen a reference. Recompute every row together.
            transfer.attach(evidence["profiles"], self.p.direction)
            for row in evidence["rows"]:
                if not row.get("quality_withheld"):
                    row["matched_mean"] = evidence["profiles"][row["name"]]["matched_mean"]
        return rows

    def fallback_docker(self, evidence: dict) -> list[dict]:
        """The open ranking's rows ranked, with the public cases of its leaders replayed in Docker (docker_public),
        each solver at most once: a verdict is kept on the evidence's own row, so a later step reuses it."""
        ranked = self.docker_public(fallbacks.rank(evidence["rows"]), evidence["texts"], skip=evidence["docker"])
        verdicts = {r["name"]: (r.get("public_docker"), r.get("docker_note")) for r in ranked}
        for row in evidence["rows"]:
            verdict, note = verdicts.get(row["name"], (None, None))
            if verdict is not None:
                row["public_docker"] = verdict
            if row.get("public_docker") is None:
                row["docker_note"] = note  # a replay not run or still pending stays visible (plan task 5)
        return fallbacks.rank(evidence["rows"])

    def fallback_ranking(self, evidence: dict) -> list[dict]:
        """Close an open fallback ranking: every row ranked by the fallback criteria (fora.fallback.rank) with the
        leaders' Docker replay, the decision recorded (state.json "decisions", every solver it measured) and its
        validation suites retired (one decision per suite; failures disclosed only now). Returns the ranking."""
        ranked = self.fallback_docker(evidence)
        cases, runs = evidence["cases"], evidence["runs"]
        decision = {"outcome": selection.FALLBACK, "winner": ranked[0]["name"] if ranked else None, "runs": runs,
                    "plan": evidence["plan"], "profiles": evidence["profiles"], "why": "fallback ranking (decision 3)",
                    "settings": evidence["policy"].record()}
        if evidence["policy"].matched:
            from fora import transfer
            decision["report"] = {"local_signal": transfer.signal(evidence["profiles"], evidence["policy"].min_gain)}
        self.record_decision(decision, kind="fallback", contenders={e["name"]: e["sha256"] for e in evidence["entries"]},
                             incumbent=None, cases=cases, extra={
                                 "ranking": [r["name"] for r in ranked], "signature": evidence.get("signature"),
                                 # plan task 5: what each solver could not be measured on, after the retries
                                 "incomplete": {r["sha256"]: r["incomplete"] for r in ranked if r.get("incomplete")},
                                 "aliases": dict(evidence.get("aliases") or {})})
        if evidence["sealed"]:
            comparison_reports = self.reports
            self.reports = {n: rep[0] for n, rep in runs.items()}
            try:
                self.close_suites()
            finally:
                self.reports = comparison_reports
        return ranked

    def rank_pool(self, pool: list[dict], *, scored: bool = True, validation=None) -> list[dict]:
        """Measure every contender on the same cases and rank them by the fallback criteria (fora.fallback.rank):
        public cases, then blocking feasibility failures, then Q on fresh validation suites (skipped when the time
        left cannot hold them; `validation`: fallback_cases); the leaders' public cases are replayed in Docker when it
        answers."""
        return self.fallback_ranking(self.fallback_evidence(pool, scored=scored, validation=validation))

    def docker_public(self, ranked: list[dict], texts: dict[str, str], *, skip: set[str] | None = None) -> list[dict]:
        """Criterion 1's Docker half: the public cases of the best [fallback] docker contenders that pass them
        natively, replayed in the official image when Docker and the images are present; re-ranked. `skip`: names
        already replayed in this ranking (they count among the leaders and are not replayed again); the names
        replayed now are added to it. A native passer without a Docker verdict keeps the reason as "docker_note" (not
        run, pending beyond the leaders, failed to run, inconclusive): a pending replay stays visible (plan task 5)."""
        count = int(self.fallback_settings.get("docker", 2) or 0)

        def noted(why: str) -> list[dict]:
            for row in ranked:
                if row.get("public_native") and row.get("public_docker") is None:
                    row["docker_note"] = why
            return fallbacks.rank(ranked)

        if not count:
            return noted("not run: [fallback] docker = 0")
        if not self.ctx.settings.run.get("docker", False):
            return noted("not run: [run] docker is off")
        try:
            if not docker_gate.available(self.ctx.settings.root):
                return noted("not run: Docker or the official images are unavailable")
        except Exception as error:  # noqa: BLE001
            return noted(f"not run: the Docker check failed ({type(error).__name__})")
        done = 0
        for row in ranked:
            if not row.get("public_native") or row["name"] not in texts:
                continue
            if done >= count:
                if row.get("public_docker") is None:
                    row["docker_note"] = f"pending: not among the {count} leader(s) replayed ([fallback] docker)"
                continue
            done += 1
            if skip is not None and row["name"] in skip:
                continue
            if skip is not None:
                skip.add(row["name"])
            try:
                report = docker_gate.replay(self.p, texts[row["name"]], list(self.p.public), root=self.ctx.settings.root,
                                            keep=self.ctx.run_dir / "fallback" / row["name"] / "docker", log=self.ctx.log)
                report = docker_gate.recheck(report, list(self.p.public), python=self.ctx.python, checker=self.checker)
                status, _problems, _ = docker_gate.verdict(report)
                row["public_docker"] = True if status == "pass" else False if status == "fail" else None
                row["docker_note"] = (None if status in ("pass", "fail")
                                      else f"pending: an inconclusive replay ({status})")
            except Exception as error:  # noqa: BLE001 - unknown, never a failure
                self.ctx.log(f"fallback: Docker replay of {row['name']} failed to run: {type(error).__name__}: {error}")
                row["docker_note"] = f"pending: the replay failed to run ({type(error).__name__}: {str(error)[:120]})"
        return fallbacks.rank(ranked)

    def construct(self, previous: Candidate | None, report: Report | None) -> Candidate | None:
        """A2's simple constraint-respecting feasible construction from the reviewed formulation (a2.construct)."""
        if self.reviewed is None:
            try:
                formulation = self._retry("A1 formulate (rescue)", self.formulate)
            except BudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001
                self.event("fallback", "no formulation", why=f"{type(error).__name__}: {error}")
                return None
            self.set_reviewed(formulation, Review("C0", HOLD, f"formulation v{formulation.version}", findings=[Finding(
                observation="Formulated during the guaranteed chain: not reviewed at C0.", owner="A5", confirmed=False)]))
        try:
            cand = self.author("a2", lambda ctx, start: a2.construct(
                self.p, self.reviewed, ctx, report=self.visible(report) if report else None, previous=start,
                gate=self.gate_cases()), start=previous, purpose="fallback")
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001
            self.event("A2", "construction failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "construction", why=f"{cand.id}" + (f" (repairs {previous.id})" if previous else ""))
        self.note_candidate(cand, "construction")
        return cand

    def rescue(self, why: str, *, pool: list[dict] | None = None, notes: dict[str, str] | None = None, validation=None,
               ledger: dict | None = None) -> dict:
        """The guaranteed chain (decision 3, fora.fallback). 1. An earlier eligible release, rechecked (shared runs).
        2. The best available solver by the fallback criteria. 3. While none passes every public case: A2's feasible
        construction, repaired with the failing public cases, until the deadline (at least the [fallback] reserve
        from now) or A2's extra [fallback] calls run out. 4. The best candidate anyway (last resort). The choice is
        designated in the registry (shared runs; state "fallback" inside a track, where the cross step or the paired
        finalize designates) with its tier and unresolved failures. Returns state "fallback".

        One ranking, identical conditions: the pool's ranking stays open (fallback_evidence) while A2's constructions
        join it, each measured on the very cases the pool was (the same public, regression and validation cases,
        limits and retries; fallback_measure) with the same Docker replay of the leaders, and it is closed once over
        every row (fallback_ranking: one decision, its suites retired). A construction is never ranked from a cheaper
        measurement beside pool rows that also carry validation failures and Q. With an empty pool the constructions'
        own ranking uses the public and regression cases. `pool` (with chain()'s `notes`, `validation` and `ledger`):
        the caller's own pool in place of steps 1 and 2's.

        In a combined run the best solver known so far is designated BEFORE anything slow (`early`): before the
        constructions, and after the end of the round once the first pool member is measured. A final step that dies
        later leaves a solver in place; the chain's own end replaces it. A designation that is already active stays
        until that end: this pool may not hold it (its limit), so nothing says that `early` would be better."""
        settings = self.ctx.settings
        if pool is None and self.shared and self.fallback(f"guaranteed chain: {why}") is not None:
            self.st["fallback"] = {"tier": None, "why": "an earlier eligible release was rechecked and rolled back",
                                   "time": _now()}
            self.save()
            return self.st["fallback"]
        # task 6: the designation is written only against the registry this ranking starts from (designate)
        self.designation_seen = registry.view(settings, self.key) if self.shared else None
        saved_deadline = self.ctx.budget.deadline
        if self.full is not None:
            self.ctx.budget.deadline = self.within_round(max(self.full, time.time() + self.rescue_reserve))
        extra = max(0, int(self.fallback_settings.get("calls", 6) or 0))
        if extra:
            self.ctx.budget.calls["a2"] = max(int(self.ctx.budget.calls.get("a2", 0)),
                                              int(self.ctx.budget.used.get("a2", 0))) + extra
        self.event("fallback", "start", why=f"{why}; {self.ctx.budget.remaining_s() / 60:.1f} min for the chain")
        ranked: list[dict] = []
        texts: dict[str, str] = {}
        cands: dict[str, Candidate] = {}
        evidence = None  # the one open fallback ranking (fallback_evidence)
        ledger = {} if ledger is None else ledger  # plan task 5: every hash the chain considered (pool, PoolLedger)

        nothing_yet = combined.enabled(settings) and not (self.designation_seen or {}).get("fallback")

        def early(found: list[dict]) -> None:
            if nothing_yet and self.designate(found, texts, cands, f"{why}; the chain goes on", notes=notes,
                                              ledger=ledger or None).get("registry"):
                seen = self.designation_seen  # advanced by this one write: any other is still a conflict
                self.designation_seen = seen | {"fallback_serial": int(seen.get("fallback_serial") or 0) + 1}
                self.save()

        try:
            pool = self.pool(ledger) if pool is None else pool
            texts = {c["name"]: c["text"] for c in pool}
            cands = {c["name"]: c["_cand"] for c in pool if c.get("_cand") is not None}
            if pool:
                late = nothing_yet and self.ctx.budget.remaining_s() <= 0
                evidence = self.fallback_evidence(pool[:1] if late else pool, validation=validation)
                if late:
                    early(fallbacks.rank(evidence["rows"]))
                    self.fallback_measure(evidence, pool)
                ranked = self.fallback_docker(evidence)
                if ranked[0]["tier"] != fallbacks.FALLBACK:
                    early(ranked)
            previous, report, attempts = None, None, 0
            while (not ranked or ranked[0]["tier"] != fallbacks.FALLBACK) and self.ctx.budget.remaining_s() > 0 \
                    and self.ctx.budget.left("a2") > 0 and attempts < 4 * max(1, extra):
                attempts += 1
                cand = self.construct(previous, report)
                if cand is None:
                    break
                text = engine.compose(cand.solver, cand.strengthening)
                entry = {"name": cand.id, "sha256": releases.sha256(text), "text": text, "candidate": cand.id,
                         "origin": cand.origin, "method": cand.method, "source": "construction", "_cand": cand}
                if evidence is None:  # nothing ranked before it: the constructions' own ranking (public, regression)
                    evidence = self.fallback_evidence([entry], scored=False)
                else:  # the very cases every row ranked so far ran (the pool's validation suites included)
                    self.fallback_measure(evidence, [entry])
                measured_as = (evidence.get("aliases") or {}).get(cand.id, cand.id)  # one row per SHA-256
                PoolLedger.add(ledger, entry, of=None if measured_as == cand.id else measured_as)
                if measured_as != cand.id:
                    self.event("fallback", "construction repeats ranked bytes", why=f"{cand.id} is byte-identical to "
                               f"{measured_as} ({entry['sha256'][:12]}): ranked once, as {measured_as}")
                report = evidence["runs"][measured_as][0]  # A2 sees only its visible rows (construct: self.visible)
                self.made.setdefault(cand.id, "construction")
                self.learn(cand, report, stage="construction", label=f"construction-{attempts}")
                self.ctx.save(f"solutions/{cand.id}/construction-{attempts}.json", report.to_dict())
                texts[cand.id], cands[cand.id] = text, cand
                ranked = self.fallback_docker(evidence)
                previous = cand
        except BudgetExceeded as error:
            self.event("fallback", "deadline", why=str(error)[:300])
        finally:
            self.ctx.budget.deadline = saved_deadline
        if evidence is not None:  # closed once, over every row it measured: one decision, identical conditions
            ranked = self.fallback_ranking(evidence)
        return self.designate(ranked, texts, cands, why, notes=notes, ledger=ledger or None)

    def designate(self, ranked: list[dict], texts: dict[str, str], cands: dict[str, Candidate], why: str, *,
                  notes: dict[str, str] | None = None, ledger: dict | None = None, reuse: dict | None = None) -> dict:
        """Record the chain's choice: the registry's fallback designation (shared runs), state "fallback". `notes`
        (sha256 -> text): a note about the chosen solver appended to the designation's "why" (chain). Plan task 5: the
        designation carries the chosen row ("rank": its incomplete flags, unknowns, distinct blockers, Docker status)
        and its per-case evidence (fora.fallback.designation_record) with the pool's accounting (`ledger`,
        PoolLedger.compact) and whether a decision's ranking was reused (`reuse`); state keeps the full ledger.
        "designated": True once the choice is in effect (the registry designation of a shared run, the track's own
        state inside a track); False when the registry refused the write (a Conflict: it moved since the ranking
        started; any other error), with the reason in "not_designated": the state, final_status() ("held") and every
        report then say so, never naming the tier and hash as designated (the review of plan task 5)."""
        if not ranked:
            record = {"tier": None, "sha256": None, "why": f"no solver exists: {why}; no model produced runnable code "
                      "before the deadline", "time": _now()}
            self.st["fallback"] = record
            self.event("fallback", "no solver", why=record["why"])
            return record
        best = ranked[0]
        note = (notes or {}).get(best["sha256"])
        cand = cands.get(best["name"])
        record = {"tier": best["tier"], "sha256": best["sha256"], "name": best["name"], "source": best.get("source"),
                  "candidate": best.get("candidate"), "unresolved": best["unresolved"],
                  "why": f"{why}; {note}" if note else why, "time": _now(),
                  "ranking": [{k: r.get(k) for k in ("name", "sha256", "tier", "public_native", "public_docker",
                                                    "docker_note", "public_failed", "blocking_count", "unknown",
                                                    "incomplete", "Q", "matched_mean", "quality_withheld", "source")}
                              for r in ranked[:8]]}
        if ledger is not None:
            record["pool_ledger"] = ledger
        if reuse is not None:
            record["reuse"] = reuse
        if cand is not None:
            record["entry"] = self.entry(cand, source=best.get("source"))
        record["designated"] = not self.shared  # a track's choice is its own state; a shared run's, the registry's
        if self.shared:
            settings = self.ctx.settings
            try:
                found = self.designation_lineage(best, cand)
                if registry.record(settings, self.key, best["sha256"]) is None:
                    info = {"candidate": best.get("candidate"), "origin": best.get("origin"),
                            "method": cand.method if cand else None, "parent": cand.parent if cand else None,
                            "run": self.run_key, "phase": self.st.get("phase"),
                            "why": f"fallback ({best['tier']}): {why}"}
                    reviews = []
                    if found.get("status") == "found":  # plan task 2: who made it, where, under which code
                        authors = found["authors"]
                        info |= {"run": found["source_run"], "track": found.get("track"), "phase": found.get("phase"),
                                 "designated_in": self.run_key, "lineage": lineage.compact(found),
                                 "provenance": lineage.provenance(found),
                                 "authorship": registry._authorship(list(authors["models"]),
                                                                    list(authors.get("sources") or []))}
                        reviews = [Path(p) for p in found.get("review_files") or [] if Path(p).is_file()]
                    registry.save_record(settings, self.key, texts[best["name"]].encode(), info=info,
                                         evidence={"fallback.json": {"ranking": record["ranking"], "why": why}},
                                         parent=self.parent_artifacts(cand) if cand else None, defects=best["unresolved"],
                                         reviews=reviews)
                else:  # an existing record: the lineage (and the authorship it establishes) as attachments
                    lineage.attach(settings, self.key, best["sha256"], found, actor=self.actor)
                if found.get("status") == "found":
                    record["lineage"] = {k: found.get(k) for k in ("source_run", "track", "phase", "authors")}
                seen = self.designation_seen or {}  # task 6: the token and designation serial the ranking saw
                fallbacks.designate(settings, self.key, best, why=f"{why}: the best available solver (decision 3)"
                                    + (f"; {note}" if note else ""),
                                    actor=f"coordinator {self.p.slug}/{self.ctx.run_dir.name}",
                                    evidence=fallbacks.designation_record(best, checker=self.key.get("checker"), extra={
                                        "pool": PoolLedger.compact(ledger),
                                        "ranking": {"size": len(ranked), "reuse": (reuse or {}).get("why")}}),
                                    expected=seen.get("token"), serial=seen.get("fallback_serial"))
                record["registry"] = True
                record["designated"] = True
            except registry.Conflict as error:  # the registry moved during the ranking: held, never retried against
                record["registry_error"] = f"Conflict: {error}"  # a newer token; the newer decision stays
                record["not_designated"] = (f"the registry refused the designation (Conflict: {error}); it keeps its "
                                            "current designation and a new ranking is required")[:600]
                before = (self.designation_seen or {}).get("token")
                moved = registry_changes(settings, self.key, before) if before else {"token": None, "events": []}
                self.comparison_required("fallback designation", before, moved | {"foreign": [
                    *(moved.get("events") or []), str(error)[:300]]}, sha=best["sha256"], candidate=best.get("candidate"),
                    why=f"the designation of {best['sha256'][:12]} was not written: {error}"[:600])
            except Exception as error:  # noqa: BLE001 - recorded; the run's state keeps the choice
                record["registry_error"] = f"{type(error).__name__}: {error}"
                record["not_designated"] = f"the designation was not written ({type(error).__name__}: {error})"[:600]
        record["pool"] = self.pool_signature()  # after the record is saved: unchanged until a new solver appears
        self.st["fallback"] = record
        loud = "LAST RESORT (fails a public case)" if best["tier"] == fallbacks.LAST_RESORT else "FALLBACK"
        if not record["designated"]:
            loud = f"NOT DESIGNATED ({record.get('not_designated')}): {loud}"
        self.event("fallback", best["tier"] if record["designated"] else "not designated",
                   why=f"{loud}: {best['name']} ({best.get('source')}) "
                   f"{best['sha256'][:12]}; unresolved: {'; '.join(best['unresolved'])[:400]}"[:1200])
        self.remember("experiments", {"event": "fallback", "candidate": best.get("candidate"), "tier": best["tier"],
                                      "decision": "designated" if record["designated"] else "not designated",
                                      "reason": why[:300]})
        return record

    def designation_lineage(self, best: dict, cand: Candidate | None) -> dict:
        """Plan task 2: the lineage of a designated solver (fora.lineage.lineage_of): the run folder that generated it
        (a paired run's track, never the finalize or cross step that designates it), its phase and code revision, the
        models that actually answered its author roles and its hash-bound reviews. {"status": "not found", ...} when no
        run folder holds these exact bytes as that candidate (a registry record of an archive). Never raises."""
        candidate = (cand.id if cand is not None else None) or best.get("candidate")
        try:
            return lineage.lineage_of(self.ctx.settings, self.p.slug, best["sha256"], candidate, hint=self.run_key)
        except Exception as error:  # noqa: BLE001 - the designation itself must not fail on its lineage
            return {"status": "not found", "why": f"lineage unreadable: {type(error).__name__}: {error}"}

    def parent_artifacts(self, cand: Candidate) -> dict:
        """The editable source of a released solver: its candidate record (solver body, A4 module, lineage) and
        the reviewed formulation."""
        run = self.ctx.run_dir
        out = {}
        if (run / "solutions" / cand.id / "candidate.json").is_file():
            out["candidate.json"] = run / "solutions" / cand.id / "candidate.json"
        if (run / FORMULATION).is_file():
            out["formulation.json"] = run / FORMULATION
        return out

    def record_decision(self, decision: dict, *, kind: str, contenders: dict[str, str], incumbent: str | None,
                        cases: list[Case], extra: dict | None = None) -> dict:
        """Append a comparison decision to state.json "decisions" (the suite store retires used suites from it)."""
        entry = selection.record(decision, kind=kind, contenders=contenders, incumbent=incumbent, cases=cases,
                                 digests={c.name: _sha(c.path) for c in cases}, extra=extra)
        # the contenders that passed every gate and qualified, best first, by hash (a first release's evidence)
        entry["ranking_sha256"] = [contenders[n] for n in decision.get("ranking") or [] if n in contenders]
        with self.lock:
            self.st.setdefault("decisions", []).append(entry)
        self.save()
        return entry

    # ----------------------------------------------------------------- suite store (amendment P0·3)

    @property
    def suite_store(self) -> suites.Store:
        """The problem's evaluator-only suite store (<state>/suites/<slug>/), shared by its runs and tracks, linked to
        the specification's exposure records beside the shared registry (shared by every worktree; issue 09)."""
        if self._suite_store is None:
            self._suite_store = suites.Store.of(self.ctx.settings, self.p.slug, self.p)
        return self._suite_store

    @property
    def run_key(self) -> str:
        return run_key_of(self.ctx.settings, self.ctx.run_dir)

    @property
    def track(self) -> str | None:
        return getattr(self.ctx.settings, "track", None)

    # ----------------------------------------------------------------- paired runs (amendment section 2, P1·4)

    @property
    def paired_mode(self) -> bool:
        """A track of a paired run (fora.paired): two starting points, development-only comparisons inside the
        track, C5 deferred to the one winner of the common comparison."""
        return bool((self.ctx.settings.run or {}).get("paired"))

    def _load_pin(self) -> dict:
        path = (self.ctx.settings.run or {}).get("paired")
        if not path:
            return {}
        try:
            return json.loads(Path(str(path)).read_text())
        except (OSError, ValueError) as error:
            self.ctx.log(f"paired: the pin {path} is unreadable ({type(error).__name__}); no incumbent copy")
            return {"error": f"unreadable pin: {error}"}

    def independence(self, binding: dict) -> str | None:
        """Why a review in a paired run is NOT an independent review (None: it is): no reviewer model answered
        (the review is missing), a model outside the pinned pair answered (another pairing is another
        experiment, never a silent fallback), or the reviewer shares the authors' model family (self-review
        through an alias or a fallback), or the reviewer is not the track's pinned A5 model."""
        pair = ((self.pin.get("experiment") or {}).get("pair")
                or config.paired_pair(self.ctx.settings.paired))
        reviewer = list(binding.get("reviewer_models_used") or [])
        authors = list(binding.get("author_models_used") or [])
        if not reviewer:
            return "no reviewer model answered: the independent review is missing"
        allowed = list(pair.values())
        on = combined.enabled(self.ctx.settings)  # a configured third reviewer may approve; authors are never assumed
        if on and (third := combined.policy(self.ctx.settings).third_reviewer):
            allowed.append(third)
        if on and not authors:
            return "no author identity: the review names nobody who wrote it"
        # recovered authorship (bytes written before this experiment) may name any model; the reviewer may not
        judged = reviewer if binding.get("authorship") == "recovered" else reviewer + authors
        outside = sorted({m for m in judged if not any(m == a or m.startswith(a + "-") for a in allowed)})
        if outside:
            return (f"model(s) {outside} outside the pinned pair {allowed} answered: another model or pairing is a "
                    "separate experiment, never a fallback inside this one")
        configured = [m for r in tracks.author_roles(str(binding.get("author") or "A2"))
                      for m in self._models(r)][:1]
        a_fam = {config.family(m) for m in (authors or configured)}
        r_fam = {config.family(m) for m in reviewer}
        if r_fam & a_fam:
            return f"self-review: the reviewer ({reviewer}) shares the model family of the authors ({authors or configured})"
        pinned = binding.get("reviewer_expected") or self._models("a5")  # a combined run's job names its reviewer
        expected = {config.family(m) for m in pinned}
        if r_fam - expected:
            return f"the reviewer answered with {reviewer}, not the track's pinned A5 model {pinned}"
        return None

    def register(self, cases: list[Case], role: str | None = None) -> None:
        """Record an unscored dataset's inputs in the suite store (overlap checks). Advisory: never fatal."""
        try:
            self.suite_store.register([c for c in cases if c.kind not in suites.SCORED_KINDS or role], run=self.run_key,
                                track=self.track, role_=role)
        except Exception as error:  # noqa: BLE001 - the overlap record must not stop a run
            self.ctx.log(f"suites: register failed: {type(error).__name__}: {error}")

    # ----------------------------------------------------------------- kit, formulation, candidates

    def _load_kit(self) -> Kit | None:
        path = self.ctx.private_root / KIT
        return Kit.from_dict(json.loads(path.read_text())) if path.is_file() else None

    def set_kit(self, kit: Kit) -> None:
        if combined.advisory(self.ctx.settings):
            kit = replace(kit, stress=feasibility.advise(kit.stress), regression=feasibility.advise(kit.regression))
        self.kit = kit
        self.ctx.save(str(self.ctx.private_root / KIT), kit.to_dict())
        self.st["kit"] = {"path": KIT, "invariants": len(kit.invariants), "tiny": len(kit.tiny),
                          "stress": len(kit.stress), "regression": [c.name for c in kit.regression],
                          "notes": kit.notes[:500]}
        self.st.setdefault("datasets", {})["stress_c2"] = _dataset("A5", "sealed C2 stress set", kit.stress)
        self.save()
        self.register([*self.p.public, *kit.tiny, *kit.stress, *kit.regression])

    def merge_regressions(self) -> dict:
        """Issue 18: the verified, disclosed regression cases of the current specification (the shared registry's suite
        of this key: every row whose input and witness are readable) join the development kit at preparation and at
        every resume, before C1. C1, C2, the incumbent check and the repair loop then run them, and a failure goes to
        its owner through the C1/C2 routing (A1 a formulation defect, A2 an implementation defect), fresh starts with
        no incumbent included. Local cases stay first and unchanged; inputs are deduplicated by canonical content with
        the one required list (fora.required), so a resume adds nothing twice; an input already public or tiny is not
        repeated. set_kit registers the new ones in the suite store as regression cases: they can never be drawn as
        validation or final cases (Store.freeze, available and honest reject inputs seen under an unscored role).
        Sealed cases are never touched (stress, validation and final suites stay as they are; no sealed name is
        shown). Unavailable registry evidence is recorded: C5, qualification and rollbacks hold on it."""
        if self.kit is None:
            return {}
        kit = self.kit
        try:
            reserved = {c.name for c in (*self.p.public, *kit.tiny, *kit.stress)}
            cases, record = required_regressions(self.p, self.ctx.settings, [("kit", kit)], reserved=reserved)
            seen = {h[0] for h in (suites.hashes(c.path) for c in (*self.p.public, *kit.tiny)) if h}
            registry_only = set(required_list.from_registry_only(record))
            contents = {e["id"]: e["content"] for e in record["cases"]}
            fresh = []
            for case in cases:
                if case.name not in registry_only or contents.get(case.name) in seen:
                    continue
                source = next(s for e in record["cases"] if e["id"] == case.name for s in e["sources"])
                expected = dict(case.expected or {}) | {"disclosed": {"by": "registry", "key_id": registry.key_id(self.key),
                                                                      "name": source.split(":", 1)[1]}}
                fresh.append(replace(case, kind=REGRESSION, expected=expected))
        except Exception as error:  # noqa: BLE001 - recorded; C5 builds the required list again and holds on it
            self.event("registry", "regressions not merged", why=f"{type(error).__name__}: {error}"[:400])
            return {}
        if fresh:
            self.set_kit(replace(kit, regression=[*kit.regression, *fresh]))
        row = {"time": _now(), "key_id": registry.key_id(self.key), "merged": [c.name for c in fresh],
               "registry": record.get("registry"), "required": len(cases), "problems": record["problems"][:10]}
        with self.lock:
            self.st.setdefault("registry_regressions", []).append(row)
        self.event("registry", "regressions merged into the kit",
                   why=f"{len(fresh)} new registry regression case(s) {row['merged'][:8]}; the kit holds "
                       f"{len(self.kit.regression)} regression case(s)"
                       + (f"; evidence incomplete: {'; '.join(record['problems'])[:300]}" if record["problems"] else ""))
        return row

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
        (self.ctx.run_dir / folder / "solve.py").write_text(self.exact.get(cand.id)
                                                            or engine.compose(cand.solver, cand.strengthening))
        return f"{folder}/candidate.json"

    def entry(self, cand: Candidate, **extra) -> dict:
        # issue 17: the phase that first recorded a candidate generated it; its code revision is kept with it
        phase = self.st.get("phase")
        self.st.setdefault("born", {}).setdefault(cand.id, {"phase": phase, "time": _now(),
                                                            "code": dict((self.st.get("code") or {}).get(phase) or {})})
        return {"id": cand.id, "origin": cand.origin, "method": cand.method, "parent": cand.parent,
                "strengthening": bool(cand.strengthening), "path": self.store(cand), "time": _now()} | extra

    def candidate(self, entry: dict) -> Candidate:
        return Candidate.from_dict(json.loads((self.ctx.run_dir / entry["path"]).read_text()))

    # ----------------------------------------------------------------- time

    def dev_deadline(self) -> None:
        """Development stages stop final_testing_minutes before the deadline (C5's reserve); while the run has no
        verified incumbent, also [fallback] reserve_minutes before it (the guaranteed chain's window, decision 3). A
        paired track whose pinned incumbent is an eligible control with a line of its own keeps no chain reserve: it
        runs no in-track chain (fora.track_lines rule point 2; the budget plan reserved none either)."""
        if self.full is not None:
            spare = 0.0 if self.st.get("incumbent") or self.incumbent_primary_expected() else self.rescue_reserve
            self.ctx.budget.deadline = self.full - self.reserve - spare

    def within_round(self, at: float) -> float:
        """`at`, never past the end of a combined run's round (fora.round.capped)."""
        return rounds.capped(rounds.declared(self.ctx.settings), at)

    def release_deadline(self, *, grace: bool) -> None:
        if self.full is not None:
            self.ctx.budget.deadline = self.within_round(max(self.full, time.time() + self.reserve)) if grace else \
                self.full

    def estimate(self, cases: list[Case]) -> float:
        return sum(c.time_limit + 5 for c in cases) / max(1, self.ctx.workers) + 15

    def expect(self, cases: list[Case]) -> float:
        """Expected time of a comparison stage: 1.5 x the frozen baseline's measured time on each case (the
        reference run), capped at the limit, else the limit. A slower challenger is skipped by need(), never
        waited for past the deadline; a solver that stops in a second no longer reserves its full limits."""
        seen = self.measured
        return sum(min(c.time_limit, 1.5 * seen[c.name]) + 5 if c.name in seen else c.time_limit + 5
                   for c in cases) / max(1, self.ctx.workers) + 15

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

    def evaluate(self, cand: Candidate, cases: list[Case], label: str, seed: int | None = None, *,
                 reuse: bool = False) -> Report:
        """Run `cand` on `cases`; the report is saved as solutions/<id>/<label>.json. `reuse` (P2; C1, C2, the
        feasibility-repair line, repair checks): a case whose result for these exact bytes, input, time limit, checker
        and interpreter is already stored is not run again (fora.evidence); the saved report lists every reused row
        and where it came from ("reused"). Never for C5, a comparison or a timing reference. A candidate that stands
        for exact recorded bytes (self.exact: a registry seed of the feasibility-repair line) runs those bytes."""
        exact = self.exact.get(cand.id)
        source = engine.seeded(exact, seed) if exact else engine.compose(cand.solver, cand.strengthening, seed=seed)
        keep = self.ctx.run_dir / "solutions" / cand.id / label

        def run(batch: list[Case]) -> Report:
            return engine.evaluate(source, batch, slug=self.p.slug, python=self.ctx.python, checker=self.checker,
                                   workers=self.ctx.workers, keep=keep)

        store = self.evidence_store() if reuse else None
        stale = len(store.stale) if store is not None else 0
        name = f"solutions/{cand.id}/{label}.json"
        report, reused = evidence.evaluate(source, cases, store=store, run=run, keep=keep, seed=seed, origin={
            "run": self.run_key, "candidate": cand.id, "label": label, "report": name, "time": _now()})
        self.ctx.save(name, report.to_dict() | ({"reused": reused} if reused else {}))
        self.ctx.log(f"{label} {cand.id}: {report.feasible}/{len(report.results)} feasible"
                     + (f" ({len(reused)} result(s) of the same bytes reused)" if reused else ""))
        if reused:
            with self.lock:
                self.st.setdefault("evidence_reused", []).append(
                    {"time": _now(), "label": label, "candidate": cand.id, "cases": len(reused),
                     "from": sorted({f"{v['from'].get('run')}:{v['from'].get('label')}" for v in reused.values()})[:5]})
        self.refreshed(store, stale, label, cand.id)
        self.exposed(cases, report, label=label, candidate=cand.id)
        return report

    def exposed(self, cases: list[Case], report: Report, *, label: str, candidate: str) -> None:
        """Exposure history of the suite cases a contender just ran; a row the published checker could not judge
        marks a defective test (a missing measurement, never the solver's failure)."""
        ids = suites.suite_ids(cases)
        if not ids:
            return
        try:
            self.suite_store.expose(ids, event=label, run=self.run_key, candidate=candidate,
                              cases=sum(1 for c in cases if (c.expected or {}).get("suite_id")))
            index = {c.name: c for c in cases}
            for row in report.results:
                sid = ((index.get(row.case) or Case("", "", 0)).expected or {}).get("suite_id")
                if sid and row.status == CHECKER_ERROR:
                    self.suite_store.defect(sid, row.case, f"{label}: {row.message[:200]}")
                    self.event("suites", "defective test", why=f"the published checker could not judge an answer on a "
                               f"case of suite {sid} ({label}): a missing measurement, not a solver failure")
        except Exception as error:  # noqa: BLE001 - the record must not stop a comparison
            self.ctx.log(f"suites: exposure record failed: {type(error).__name__}: {error}")

    def review(self, checkpoint: str, fn, /, *args, subject: str, author: str, version: int | None = None,
               artifact: Candidate | None = None, authors: list[str] | None = None, bind: dict | None = None,
               **kw) -> Review:
        """Call an A5 review (retried once on an error; a review that cannot be obtained is a HOLD) and land the
        decision in the history. A5 writes the shareable record reviews/C<k>-<n>.json itself (next free n); the
        coordinator adds the binding beside it (C<k>-<n>.binding.json) and writes the record itself only when
        A5 wrote none. `artifact`: the candidate reviewed (its exact SHA-256 and parent join the binding);
        `authors`: the models that really wrote it when they did not work in this run (recovered authorship);
        `bind`: more facts the decision is bound to (environment, replay evidence). In a paired run a PASS that is
        not an independent review (self.independence) becomes HOLD. C5's deterministic checks (checkpoint C5) are
        never an approval: the guard applies to the separate approval (C5A), whose reviewer is only the model that
        answered the approval call, and which must name exactly the artifact's SHA-256 (and its parent, issue 23) in
        every mode. Issue 23: every approval binding carries review_status (review_status()) in every run mode; a
        non-independent approval PASS becomes HOLD in a paired run or with [release] independent_review = "require"."""
        folder = self.ctx.run_dir / "reviews"
        before = set(self._records(folder, checkpoint))
        started = time.time()
        job, made = changes.job_of(args, kw)  # a combined run's job: who answered is read by call id, not by time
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
        if job is not None:
            written = changes.own_record(written, review)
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
        approval = checkpoint == a5.APPROVAL
        if approval:  # only the approval call itself answers for the approval: never an audit or a dispute's call
            binding["reviewer_models_used"] = role_models(self.ctx.run_dir, a5.APPROVAL_ROLE, since=started)
        if authors is not None:  # bytes written elsewhere (a paired winner, a historical version): their real authors
            binding |= {"author_models_used": list(authors), "authorship": "recovered"}
        if approval or authors is not None:
            a_side = binding["author_models_used"] or author_models[:1]
            r_side = binding["reviewer_models_used"] or a5_models[:1]
            binding |= {"same_model": bool(set(a_side) & set(r_side)),
                        "same_family": bool({tracks.family(m) for m in a_side} & {tracks.family(m) for m in r_side})}
        if job is not None and not approval:  # names this change's writer, not every author of the bytes
            binding |= changes.reviewer_facts(job, made, authors) | {"scope": changes.SCOPE}
        if artifact is not None:
            binding |= {"artifact_sha256": self.exact_sha(artifact), "parent": artifact.parent, "origin": artifact.origin}
        if approval:  # plan task 8: the exact expected parent (or explicit root), the protocol, a silent fallback
            binding |= {"expected_parent": self.expected_parent(artifact) if artifact is not None else None,
                        "protocol_digest": self.approval_protocol(),
                        "reviewer_fallback": role_fallbacks(self.ctx.run_dir, a5.APPROVAL_ROLE, since=started)}
        binding |= dict(bind or {})
        if checkpoint == "C5":  # the deterministic checks only: never an approval, so no reviewer is expected here
            binding["deterministic"] = True
        if approval:  # bound to exactly these bytes and (issue 23) their parent, whatever the decision
            given = ((review.evidence or {}).get("approval") or {}) if isinstance(review.evidence, dict) else {}
            named = given.get("sha256")
            if (named != binding.get("artifact_sha256") or given.get("bound") is False
                    or given.get("parent", binding.get("parent")) != binding.get("parent")):
                binding["unbound"] = True
            if binding.get("unbound") and review.decision == PASS:  # the approval must name exactly these bytes
                review = replace(review, decision=HOLD, findings=[*review.findings, Finding(
                    observation=f"The release approval names {str(named)[:12] or 'no bytes'} (parent "
                                f"{given.get('parent')}), not the package {str(binding.get('artifact_sha256'))[:12]} "
                                f"(parent {binding.get('parent')}): it does not approve this release.",
                    owner="A5", severity="major", confirmed=True)])
                binding |= {"decision": HOLD, "unbound": True}
        if binding["track"] and binding["same_model"] and review.decision == PASS and checkpoint != "C5":
            review = tracks.reject_same_model(review, binding)  # inside a track a same-model PASS cannot approve
            binding |= {"decision": review.decision, "same_model_rejected": True}
        if (self.paired_mode or approval) and checkpoint != "C5":
            # Issue 23: a release approval is labelled in EVERY run mode from the identities that actually answered
            # (review_status); a paired run, or [release] independent_review = "require", holds a non-independent one.
            status, why = review_status(binding) if approval else (None, None)
            why = why or (self.independence(binding) if self.paired_mode else None)
            binding["independent"] = why is None
            if self.paired_mode:
                binding["experiment"] = (self.pin.get("experiment") or {}).get("id")
            if approval:
                binding["review_status"] = status if status != INDEPENDENT or why is None else UNVERIFIED
            if why:
                binding["not_independent"] = why
            if why and review.decision == PASS and (self.paired_mode or independent_required(self.ctx.settings)):
                review = replace(review, decision=HOLD, findings=[*review.findings, Finding(  # the candidate holds
                    observation=f"Not an independent review in a paired run: {why}." if self.paired_mode else
                    f"Not an independent release approval ({binding['review_status']}): {why}; [release] "
                    "independent_review = \"require\" holds it.", owner="A5", severity="major", confirmed=True)])
                binding["decision"] = HOLD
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

    def expected_parent(self, cand: Candidate) -> str | None:
        """Plan task 8: the parent a release approval of `cand` must bind, from a record other than the candidate file:
        the paired nominee's entry (parent_expected, set by fora.paired.release_one), else the first entry of this
        run's state that recorded the candidate (its parent as recorded then), else the candidate's own parent."""
        if self.parent_expected is not None:
            return self.parent_expected[1]
        for entry in [*(self.st.get("candidates") or []), *(self.st.get("verified") or []), self.st.get("baseline"),
                      self.st.get("incumbent")]:
            if isinstance(entry, dict) and entry.get("id") == cand.id and "parent" in entry:
                return entry.get("parent")
        return cand.parent

    def approval_protocol(self) -> str | None:
        """Plan task 8: the protocol a release approval is bound to: in a paired run the protocol frozen at launch,
        authenticated against its launch record (None when it cannot be: the approval is then never independent);
        elsewhere the comparison protocol of the resolved settings (protocol_digest)."""
        pin = (self.ctx.settings.run or {}).get("paired")
        if not pin:
            return protocol_digest(self.ctx.settings)
        from fora import paired

        try:
            saved, problems = paired.authenticate(Path(str(pin)).parent)
        except Exception:  # noqa: BLE001
            return None
        return (saved or {}).get("digest") if saved and not problems else None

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
        if any(c.name in text or c.path in text for c in (self.kit.stress if self.kit else [])):
            return True
        try:  # undisclosed validation and final suite cases are sealed too
            return any(re.search(rf"(?<![A-Za-z0-9_.-]){re.escape(n)}(?![A-Za-z0-9_])", text)
                       for n in self.suite_store.sealed_names(self.run_key))
        except Exception:  # noqa: BLE001
            return False

    def visible(self, report: Report) -> Report:
        """The report as authors may see it: validation suite rows and undisclosed stress rows removed, disclosed
        ones as regression."""
        disclosed = {c.name for c in self.kit.regression} if self.kit else set()
        rows = []
        for r in report.results:
            if r.kind in suites.SCORED_KINDS:
                continue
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

    # ----------------------------------------------------------------- failure history (reviewer item P1-c)

    @property
    def repair_settings(self) -> dict:
        """[repair] (fora.toml) over the defaults REPAIR."""
        return dict(REPAIR) | selection.section(self.ctx.settings, "repair")

    def _setting(self, name: str, default, cast=int):
        try:
            return cast(self.repair_settings.get(name, default))
        except (TypeError, ValueError):
            return default

    def _flag(self, name: str, default: bool) -> bool:
        value = self.repair_settings.get(name, default)
        return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")

    def evidence_store(self) -> evidence.Store | None:
        """The problem's evidence store (fora.evidence, P2) when [repair] reuse_evidence is on, else None. Its key
        covers the problem name and the concurrent case runs the engine is given here (canonical run settings)."""
        if not self._flag("reuse_evidence", True):
            return None
        if self._evidence is None:
            self._evidence = evidence.Store(evidence.folder_of(self.ctx.settings, self.p.slug), python=self.ctx.python,
                                            checker=self.checker, slug=self.p.slug, workers=self.ctx.workers)
        return self._evidence

    def refreshed(self, store: evidence.Store | None, before: int, label: str, candidate: str) -> None:
        """Plan task 7: stored results that no longer verified (missing, corrupt, changed or unverifiable evidence)
        ran again; say so in the log and state.json "evidence_refreshed" (the store keeps the stale record aside)."""
        if store is None or len(store.stale) <= before:
            return
        stale = store.stale[before:]
        why = sorted({s["why"] for s in stale})
        self.ctx.log(f"{label} {candidate}: {len(stale)} stored result(s) did not verify and ran again: "
                     + "; ".join(why)[:300])
        with self.lock:
            self.st.setdefault("evidence_refreshed", []).append(
                {"time": _now(), "label": label, "candidate": candidate, "cases": len(stale), "why": why[:5]})

    def history_start(self) -> None:
        """Copy the failure history of the EARLIER runs of this problem and registry key into this run's history file
        (fora.lessons.import_earlier; once per run, at the first phase). A paired run's track excludes its paired run
        folder: the sibling track's history stays unread while the experiment runs. Never fatal."""
        self.registry_history()
        try:
            if lessons.load(self.ctx.run_dir).get("earlier_from") is not None:
                return
            try:
                key_id = registry.key_id(self.key)
            except Exception:  # noqa: BLE001 - no key: entries of any key are read
                key_id = None
            exclude = self.ctx.run_dir.parent if self.paired_mode else self.ctx.run_dir
            read = lessons.import_earlier(self.ctx.run_dir, self.ctx.settings.runs_dir, self.p.slug, key_id=key_id,
                                          runs=self._setting("history_runs", 6), exclude=exclude)
            if read:
                count = len(lessons.load(self.ctx.run_dir)["earlier"])
                self.event("history", "earlier runs", why=f"{count} failure-history entries of earlier runs "
                           f"({len(read)} file(s)) carried into A1's revisions and A2's prompts")
        except Exception as error:  # noqa: BLE001 - the history is an aid
            self.ctx.log(f"history: {type(error).__name__}: {error}")

    def registry_history(self) -> None:
        """Plan task 2: the surviving DISCLOSED diagnostics of hashes without a failure history of their own (archived
        and legacy solvers): one history entry per hash with a failed_by record on the registry's regression suite of
        this key (the case, its input identity, the failure class of the captured detail or the case, the checker's
        first line, else the recorded why), refreshed at every phase start (fora.lessons.set_registry: a restart never
        duplicates them). A paired track never takes what its open sibling track recorded. Never fatal."""
        try:
            from fora import failures as details

            settings = self.ctx.settings
            paths = {c.name: c for c in registry.regression_suite(settings, self.key)["cases"]}
            key_id = registry.key_id(self.key)
            found: dict[str, dict] = {}
            for row in registry.regression_rows(settings, self.key):
                case = paths.get(row.get("name"))
                digest_, size = self._input(case.path if case else None)
                for failure in row.get("failed_by") or []:
                    sha = failure.get("sha256")
                    if not sha or self.sibling_record(failure.get("actor")):
                        continue
                    note = failure.get("detail") if isinstance(failure.get("detail"), dict) else {}
                    checker = note.get("checker") if isinstance(note.get("checker"), dict) else {}
                    message = checker.get("first_line") or str(failure.get("why") or "")
                    info = (registry.record(settings, self.key, sha) or {}).get("info") or {}
                    entry = found.setdefault(sha, {
                        "time": float(failure.get("time") or 0.0), "run": "registry", "key_id": key_id,
                        "stage": "registry", "label": "registry failed_by", "candidate": sha[:12], "sha256": sha,
                        "method": info.get("method") or info.get("label") or "recorded solver", "how": "registry record",
                        "origin": info.get("origin"), "failures": [], "cases": 0, "passed": 0, "failed": 0})
                    entry["failures"].append({
                        "case": row.get("name"), "kind": REGRESSION,
                        "class": note.get("status") or (row.get("expected") or {}).get("class") or "failed",
                        "blocking": feasibility.known_feasible(case), "known": feasibility.known_feasible(case),
                        "message": details.first_line(message, lessons.MESSAGE), "input": digest_, "bytes": size,
                        "limit": case.time_limit if case else row.get("time_limit")})
            for entry in found.values():
                entry["failures"] = entry["failures"][:lessons.MAX_FAILURES]
                entry["cases"] = entry["failed"] = len(entry["failures"])
            lessons.set_registry(self.ctx.run_dir, sorted(found.values(), key=lambda e: e["time"]))
        except Exception as error:  # noqa: BLE001 - the history is an aid
            self.ctx.log(f"history: registry diagnostics: {type(error).__name__}: {error}")

    def _input(self, path: str | None) -> tuple[str | None, int | None]:
        """(SHA-256 prefix of an input file's bytes, its size), memoized by path, size and modification time."""
        if not path:
            return None, None
        try:
            stat = Path(path).stat()
        except OSError:
            return None, None
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._inputs:
            self._inputs[key] = (_sha(path) or None, stat.st_size)
        return self._inputs[key]

    def case_index(self) -> dict[str, Case]:
        """Every development case by name: public, the kit's tiny, regression and stress cases, and TRAIN."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        stored = [Case.from_dict(c) for c in (self.st.get("cases") or {}).get(TRAIN, [])]
        return {c.name: c for c in (*self.p.public, *stored, *kit.stress, *kit.tiny, *kit.regression)}

    def learn(self, cand: Candidate, report: Report, *, stage: str, label: str, review: Review | None = None) -> None:
        """One failure-history entry (fora.lessons, P1-c): the candidate, its exact SHA-256, method, how it was made,
        parent and formulation version, its VISIBLE failing cases (shareable names only: never a sealed case) with the
        failure class, whether the case is a known-feasible blocking regression case, the checker's first message
        line, the input's SHA-256 prefix and size, and what was tried (A2's notes, the review's diagnosis). Recorded
        for passing candidates too (no failures), so a later reader sees what worked. Never fatal."""
        try:
            from fora import failures as details

            shareable = self._shareable()
            index = self.case_index()
            blocking = set(self.blocking_failures(report))
            visible = [r for r in self.visible(report).results if r.case in shareable]
            failed = [r for r in visible if not r.ok]
            rows = []
            for r in failed[:lessons.MAX_FAILURES]:
                case = index.get(r.case)
                info = feasibility.classify(r, case, direction=self.p.direction)
                digest_, size = self._input(case.path if case else None)
                rows.append({"case": r.case, "kind": r.kind, "class": info["class"] or r.status,
                             "blocking": r.case in blocking, "known": feasibility.known_feasible(case),
                             "message": details.first_line(r.message, lessons.MESSAGE), "input": digest_,
                             "bytes": size, "seconds": r.seconds, "limit": r.limit})
            diagnosis = []
            if review is not None:
                diagnosis = [str(f.hypothesis)[:lessons.DIAGNOSIS] for f in review.findings
                             if f.confirmed and f.hypothesis and f.owner in ("A1", "A2")][:3]
            try:
                key_id = registry.key_id(self.key)
            except Exception:  # noqa: BLE001
                key_id = None
            entry = {"time": _now(), "run": self.run_key, "key_id": key_id, "stage": stage, "label": label,
                     "candidate": cand.id, "sha256": self.exact_sha(cand), "method": cand.method,
                     "origin": cand.origin, "parent": cand.parent, "how": self.made.get(cand.id),
                     "formulation": cand.formulation_version or None, "cases": len(visible),
                     "passed": len(visible) - len(failed), "failed": len(failed), "failures": rows,
                     "decision": review.decision if review is not None else None,
                     "tried": str(cand.notes or "")[:lessons.TRIED], "diagnosis": diagnosis}
            with self.lock:
                lessons.record(self.ctx.run_dir, entry)
        except Exception as error:  # noqa: BLE001 - the history is an aid
            self.ctx.log(f"history: {type(error).__name__}: {error}")

    # ----------------------------------------------------------------- baseline phase

    def begin(self, phase: str) -> None:
        self.st["phase"] = phase
        self.st["status"] = "running"
        self.st["clock"]["phase_started"] = _now()
        # the code that generates this phase's candidates (provenance, issue 17): a commit, never a branch name
        self.st.setdefault("code", {}).setdefault(phase, code_revision(self.ctx.settings.root) | {"time": _now()})
        if self.full is not None:
            self.st["clock"]["deadline"] = self.full
        self.event(phase, "start", why=f"{self.ctx.budget.remaining_s() / 60:.1f} min left")
        self.history_start()

    def end(self) -> None:
        clock = self.st["clock"]
        if clock.get("phase_started"):
            clock["spent_s"] = round(float(clock.get("spent_s") or 0.0) + time.time() - clock["phase_started"], 1)
            clock["phase_started"] = None
        if self.full is not None:
            self.ctx.budget.deadline = self.full
        if self.st["status"] == "running":
            self.st["status"] = self.final_status()
            if self.paired_mode and self.st.get("phase") == "improve":
                self.st["status"] = "closed"  # the track's shortlist is final (state "paired")
        self.save()

    def final_status(self) -> str:
        """Never "unresolved" (decision 3): "released" (published), the tier the guaranteed chain designated
        ("fallback", "last-resort"), "held" (the chain chose a solver but the registry refused its designation: state
        "fallback" "designated" False), "rolled-back" (the chain restored an earlier eligible release), "verified" (a
        verified incumbent whose release is pending while the registry holds an eligible one), or "no-solver" (no
        model produced runnable code before the deadline)."""
        inc = self.st.get("incumbent") or {}
        chain = self.st.get("fallback") or {}
        released = bool(inc.get("released") and inc.get("published", True))
        if released and chain.get("tier") and self.shared:  # released once, but nothing is eligible now
            try:
                released = registry.view(self.ctx.settings, self.key)["incumbent"] is not None
            except Exception:  # noqa: BLE001
                pass
        if released:
            return "released"
        if chain.get("tier") and chain.get("designated") is False:
            return "held"
        if chain.get("tier"):
            return chain["tier"]
        if chain.get("why", "").startswith("an earlier eligible"):
            return "rolled-back"
        return "verified" if inc else "no-solver"

    def protocol_gate(self) -> bool:
        """Plan task 8: a paired track's phase authenticates the protocol frozen at launch before any work (protocol.json
        against launch.json, pin.json, budget.json and its own run.protocol_digest) and checks that it runs under it
        (fora.paired.worker_check; build_context gives a worker the frozen configuration). False: the phase HOLDS
        (state "protocol", status "held", the track closed without a nominee); finalize then holds its nominees too
        (fora.paired.track_protocol). Every other run passes."""
        run = self.ctx.settings.run or {}
        if not self.paired_mode or run.get("paired_final"):
            return True
        from fora import paired

        phase = self.st.get("phase") or "phase"
        try:
            report = paired.worker_check(Path(str(run["paired"])).parent, self.ctx.settings, self.p)
        except Exception as error:  # noqa: BLE001 - an unreadable protocol is a hold, never a pass
            report = {"held": True, "integrity": [f"{type(error).__name__}: {error}"],
                      "why": f"the protocol gate failed: {type(error).__name__}: {error}"}
        self.st.setdefault("protocol", {})[phase] = {k: report.get(k) for k in ("time", "digest", "held", "why",
                                                                                "integrity", "legacy")} \
            | {"differences": (report.get("differences") or [])[:20]}
        if not report.get("held"):
            self.event("protocol", "authenticated", why=str(report.get("why"))[:300])
            return True
        self.st["status"] = "held"
        rec = self.st.setdefault("paired", {})
        rec.update(nominees=[], closed=_now(), held=str(report.get("why"))[:600])
        self.event("protocol", "hold", why=str(report.get("why"))[:600])
        self.save()
        return False

    def baseline_phase(self) -> dict:
        self.begin("baseline")
        if not self.protocol_gate():
            self.end()
            return self.st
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
                    self.unresolved(self.boundary_stop(error) or f"budget spent before a verified baseline: {error}")
            except Exception as error:
                self.event("error", "exception", why=f"{type(error).__name__}: {error}",
                           trace=traceback.format_exc()[-3000:])
                if not self.st.get("incumbent"):
                    self.unresolved(f"baseline phase failed: {type(error).__name__}: {error}")
            inc = self.st.get("incumbent")
            if inc and not inc.get("released") and not self.release_tried(inc["id"]):
                self.release(grace=True)  # a verified (C2) baseline that has not passed C5 yet
            if self.incumbent_primary_expected():  # fora.track_lines rule point 2: the pinned eligible incumbent is
                if not inc:  # the problem's solver; an in-track chain would eat the incumbent line's claim
                    self.event("fallback", "not run", why="a paired track whose pinned incumbent is an eligible control "
                               "with a line of its own: no in-track chain (the incumbent line is primary; finalize "
                               "keeps the problem-level chain)")
            else:
                self.ensure_solver()  # decision 3: never unresolved
            return self.st
        finally:
            self.end()

    def _baseline_body(self) -> None:
        self.prepare_inputs()
        self.build_baseline()

    def prepare_inputs(self) -> None:
        """Steps 1-2: the reviewed formulation, A5's kit and suites, A6's training cases."""
        ctx = self.ctx
        # 1. A1 formulates while A5 prepares its independent kit from the specification alone.
        formulation, kit = None, None
        early = self.gate_size() > 0 and not (self.st.get("cases") or {}).get(TRAIN)
        wanted = [k for k in suites.SCORED_KINDS if not (self.st.get("suites") or {}).get("draws", {}).get(k)]
        drawn: dict[str, tuple[list[Case], dict]] = {}
        if self.kit is not None:
            self.merge_regressions()  # issue 18: a resumed run's kit takes the registry's regressions before C1
        if self.reviewed is None or self.kit is None or early or wanted:
            with ThreadPoolExecutor(max_workers=3 + len(wanted)) as pool:
                f1 = pool.submit(self._retry, "A1 formulate", self.formulate) if self.reviewed is None else None
                f5 = pool.submit(self._retry, "A5 prepare", a5.prepare, self.p, ctx) if self.kit is None else None
                f6 = pool.submit(self._a6_datasets) if early else None

                def verifier() -> str:  # A5's verifier checks witnesses only when no checker is published
                    return f5.result().verifier if f5 is not None else (self.kit.verifier if self.kit else "")

                # A5's validation suites: its own generators, written from the specification in parallel
                fv = {kind: pool.submit(self.suite_job, kind, verifier) for kind in wanted}
                formulation = f1.result() if f1 else None
                try:
                    kit = f5.result() if f5 else self.kit
                except BudgetExceeded:
                    raise
                except Exception as error:
                    kit = Kit(invariants=[], verifier="", tiny=[], stress=[],
                              notes=f"A5 prepare failed: {type(error).__name__}: {error}")
                    self.event("A5", "prepare failed", why=kit.notes)
                built = f6.result() if f6 else None
                drawn = {kind: future.result() for kind, future in fv.items()}
            if kit is not self.kit:
                self.set_kit(kit)
                self.event("A5", "kit", why=f"{len(kit.tiny)} tiny, {len(kit.stress)} stress, {len(kit.invariants)} invariants")
                self.merge_regressions()  # issue 18: before any suite is frozen and before C1
            if built is not None:
                self.record_datasets(self.a6_cases(built), {})
                self.choose_gate(built["train"])
            for kind, (cases, info) in drawn.items():  # after A6's TRAIN is registered: overlap is checked against it
                self.freeze_suite(kind, cases, info, purpose="frozen before search")
            self.coverage()
        # 2. C0 (a paired track: the fresh line's build stops at its boundary, fora.track_lines rule point 2)
        self.fresh_build_boundary(before="C0")
        if self.reviewed is None:
            from fora import dossier  # A1's literature stage runs inside a1.formulate

            found = dossier.load(ctx.run_dir)
            if found is not None:
                self.event("A1", "literature", why=dossier.summary(found))
            self.event("A1", "formulation", why=f"v{formulation.version}: {len(formulation.requirements)} requirements, "
                       f"{len(formulation.methods)} methods")
            formulation, review = self.c0(formulation)
            self.set_reviewed(formulation, review)

    def build_baseline(self) -> None:
        """Steps 3-6: build, first run, baseline, release; next method on repeated failure. P1-a: a problem whose
        blocking cases keep defeating solvers starts with the feasibility-repair line (seeded from the strongest
        available solver) instead of fresh method cycling, and runs it again after a method that ends on those cases."""
        self.fresh_build_boundary(before="A2")
        if self.try_feasibility_line("before the first build"):
            return
        tried = self.st["methods"]["tried"]
        method = self.next_method(tried)
        while method is not None:
            tried.append(method.name)
            self.st["methods"]["current"] = method.name
            self.event("method", "start", why=f"{method.name} ({method.family})")
            if self.develop(method):
                return
            if self.try_feasibility_line(f"after {method.name}"):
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

    def author(self, role: str, work, *, start: Candidate | None = None, purpose: str = "build"):
        """Every model-written change goes through here: `work(ctx, start)` is one author call of `role` from `start`.
        `purpose`: "build", "integrate", "search", "model" or "fallback". A combined run's team decides here who writes
        (fora.team); every other run has one author per role."""
        return work(self.ctx, start)

    def formulate(self) -> Formulation:
        return self.author("a1", lambda ctx, _start: a1.formulate(self.p, ctx), purpose="model")

    def revise(self, formulation: Formulation, review: Review) -> Formulation:
        return self.author("a1", lambda ctx, _start: a1.revise(self.p, formulation, self.visible_review(review), ctx),
                           purpose="model")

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
                formulation = self.revise(formulation, review)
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

    def build(self, method: Method, *, how: str = "build") -> Candidate | None:
        """A2 builds `method` from the reviewed formulation. `how` labels the candidate in the failure history
        ("build"; "rebuild" for a fresh build after a repeated failure; "revision" after A1 corrected the model). A2's
        prompt carries the failure history (fora.lessons, P1-c), so a fresh build keeps what earlier attempts learned."""
        try:
            cand = self.author("a2", lambda ctx, _start: a2.build(self.p, self.reviewed, method, ctx,
                                                                  gate=self.gate_cases()))
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A2", "build failed", why=f"{method.name}: {type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "built", why=f"{cand.id} for {method.name}" + self._gate_note(cand))
        self.made.setdefault(cand.id, how)
        self.note_candidate(cand, "build")
        return cand

    def repair(self, cand: Candidate, review: Review, report: Report, *, how: str = "repair") -> Candidate | None:
        try:
            new = self.author("a2", lambda ctx, start: a2.repair(
                self.p, self.reviewed, start, self.visible_review(review), ctx, self.visible(report),
                gate=self.gate_cases()), start=cand)
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A2", "repair failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "repaired", why=f"{cand.id} -> {new.id}" + self._gate_note(new))
        self.made.setdefault(new.id, how)
        self.note_candidate(new, "repair")
        return new

    @staticmethod
    def owners(review: Review) -> set[str]:
        """The authors a C1/C2 review asks to act: owners of its confirmed findings. Review.owners() also counts
        every feedback key, and A5 writes feedback for both A1 and A2 at every C1, so it cannot route."""
        return {f.owner for f in review.findings if f.confirmed and f.owner in ("A1", "A2")}

    @staticmethod
    def signature(report: Report | None, review: Review) -> tuple:
        """The COARSE failure signature: status + message prefix (digits normalised, first 48 characters) per failed
        case; the confirmed findings when every case passed. It only recognizes loops (same_failure_limit): plan task
        7 found 14 parent/repair pairs sharing it with different diagnostics, so it never decides a review's reuse
        (review_context does)."""
        rows = [] if report is None else [r for r in report.results if not r.ok]
        if rows:
            return tuple(sorted((r.case, _failure_class(r), re.sub(r"\d+", "#", r.message)[:48]) for r in rows))
        return tuple(sorted((f.owner, f.requirement or "", re.sub(r"\d+", "#", f.observation)[:48])
                            for f in review.findings if f.confirmed))

    def review_context(self, checkpoint: str, cand: Candidate, cases: list[Case], report: Report) -> dict:
        """Plan task 7: everything an A5 C1/C2 review was given that a reused review would have to share: the
        checkpoint, the reviewed formulation (digest of its whole record), the method assumptions (the method's own
        entry in that formulation and the candidate's method, MIP flags and origin), every case's digests in order
        (fora.required.frozen: raw input and witness bytes, expectation, checker version, limit), every row's complete
        diagnostics (failure_diagnostics) and the SHA-256 of every output A5 inspects, and A5's own kit (invariants
        and verifier)."""
        formulation = self.reviewed.to_dict() if self.reviewed else None
        method = next((m for m in (self.reviewed.methods if self.reviewed else []) if m.name == cand.method), None)
        kit = self.kit
        return {"checkpoint": checkpoint,
                "formulation": _sha_json(formulation) if formulation is not None else None,
                "method": {"name": cand.method, "entry": _sha_json(asdict(method)) if method else None,
                           "uses_mip": cand.uses_mip, "exports_model": cand.exports_model, "origin": cand.origin},
                "cases": [[c.name, c.kind, required_list.frozen(c)] for c in cases],
                "diagnostics": failure_diagnostics(report),
                "outputs": [[r.case, r.output_sha256] for r in report.results],
                "kit": _sha_json({"invariants": kit.invariants, "verifier": kit.verifier}) if kit else None}

    def review_memo(self, review: Review, report: Report, *, cand: Candidate | None = None,
                    cases: list[Case] | None = None, checkpoint: str | None = None, decision: str | None = None) -> dict:
        """What reuse_review compares a later review with: the review, its record and the record A5 itself wrote
        ("origin": a reused review names the review it reused), the coarse signature (loops only), the diagnostic
        context (review_context), the exact bytes reviewed and A5's own decision before the blocking check
        (`decision`)."""
        context = self.review_context(checkpoint or review.checkpoint, cand, cases, report) \
            if cand is not None and cases is not None else None
        origin = (review.evidence or {}).get("reused_from") if isinstance(review.evidence, dict) else None
        return {"review": review, "record": self.last_record, "origin": origin or self.last_record,
                "names": [r.case for r in report.results], "signature": self.signature(report, review),
                "subject": review.subject, "context": context, "sha256": self.exact_sha(cand) if cand else None,
                "a5": decision}

    def reuse_review(self, checkpoint: str, previous: dict | None, report: Report, cand: Candidate, *,
                     cases: list[Case] | None = None) -> Review | None:
        """P2, plan task 7: A5's previous review at this checkpoint (same develop loop), reused instead of a new A5 call
        only when nothing it was given has changed: A5's OWN decision was REVISE (never an approval, nor a PASS or
        HOLD the blocking check overruled), the new candidate fails, its diagnostic context (review_context: the
        checkpoint, formulation, method assumptions, case digests, every row's complete checker message, failure
        class, exit and output) is identical, and no finding depends on changed source: a finding owned by a code
        author (A2, A3, A4) was made about the bytes reviewed, so changed bytes get a fresh review. The coarse
        signature never decides this. A reused review is only ever a REVISE; it carries the previous findings and
        tells A2 that its change left every failure as it was. Recorded as its own reviews/C<k>-<n>.json with a
        binding naming the A5 record it reuses ("reused_from"), the candidate's SHA-256 and the context's SHA-256.
        [repair] reuse_reviews."""
        if not previous or not self._flag("reuse_reviews", True) or previous["review"].decision != REVISE:
            return None
        if previous.get("a5") != REVISE or report.all_ok() or previous.get("context") is None or cases is None:
            return None
        context = self.review_context(checkpoint, cand, cases, report)
        changed = [k for k in context if context[k] != previous["context"].get(k)]
        if changed:
            self.ctx.log(f"{checkpoint} {cand.id}: A5 reviews again: its {', '.join(changed)} differ from "
                         f"{previous['record']}")
            return None
        sha = self.exact_sha(cand)
        on_source = [f for f in previous["review"].findings if f.owner in CODE_AUTHORS]
        if sha != previous.get("sha256") and on_source:
            self.ctx.log(f"{checkpoint} {cand.id}: A5 reviews again: {len(on_source)} finding(s) of "
                         f"{previous['record']} are about source that changed")
            return None
        origin = previous.get("origin") or previous["record"]
        old = previous["review"]
        note = (f"A5's review {origin} of {previous['subject']} is reused for {cand.id}: it fails exactly "
                f"as {previous['subject']} did (the same cases, failure classes, complete checker messages and outputs),"
                " so the change left every failure as it was. Change what the failing cases need.")
        feedback = dict(old.feedback)
        feedback["A2"] = note + ("\n" + feedback["A2"] if feedback.get("A2") else "")
        review = replace(old, subject=cand.id, feedback=feedback,
                         evidence=dict(old.evidence or {}) | {"reused_from": origin})
        record = self._reserve(self.ctx.run_dir / "reviews", checkpoint)
        self._counter(checkpoint)
        name = str(record.relative_to(self.ctx.run_dir))
        reused = {"from": origin, "subject": previous["subject"], "context": _sha_json(context),
                  "same_bytes": sha == previous.get("sha256"),
                  "why": "identical diagnostic context" + (" and bytes" if sha == previous.get("sha256") else
                                                           "; no finding about the changed source")}
        if previous["record"] != origin:
            reused["via"] = previous["record"]
        record.write_text(json.dumps(review.to_dict() | {"reused": reused}, indent=2, default=str))
        binding = {"checkpoint": checkpoint, "record": name, "decision": review.decision, "subject": cand.id,
                   "author": "A2", "reviewer": "A5", "reused_from": origin, "reused": reused,
                   "artifact_sha256": sha, "parent": cand.parent, "origin": cand.origin,
                   "reviewer_models_used": [], "phase": self.st.get("phase"), "time": _now(),
                   "formulation_version": self.reviewed.version if self.reviewed else None}
        record.with_name(record.stem + ".binding.json").write_text(json.dumps(binding, indent=2))
        self.last_record = name
        self.event(checkpoint, "review reused", decision=review.decision, subject=cand.id, record=name,
                   why=f"identical diagnostic context to {previous['subject']} ({origin}): no new A5 call")
        return review

    C1_HOLD_ADVANCES = True  # a combined run's team does not go on to C2 without C1's PASS (fora.team)

    def develop(self, method: Method, *, start: Candidate | None = None, repair: str | None = None,
                stage: str = "C2") -> bool:
        """Steps 3-6 for one method: build, C1, C2, freeze, release, with C1/C2 routing. True once a baseline
        is frozen (released or not).

        Failure-driven repair (`repair` = why; improve phase): start from `start` at `stage` (or from a fresh build
        of `method` at C1 when start is None). Every repaired candidate reruns its checkpoint's full set (C2:
        public, tiny, every regression case, stress and the gate cases); a PASS freezes it as the new baseline
        and incumbent and releases it without grace (the caller restores the previous incumbent unless that
        release passed)."""
        repair_limit = int(self.b.get("repairs", 3))
        same_limit = max(1, int(self.b.get("same_failure_limit", 2)))
        revision_limit = int(self.b.get("formulation_revisions", 2))
        gate = self.gate_cases()
        if start is None:
            cand = self.build(method)
            if cand is None:
                return False
            stage = "C1"
        else:
            cand = start
        repairs = revisions = rebuilds = 0
        seen: Counter = Counter()
        frozen = False
        last: dict[str, dict] = {}  # checkpoint -> the previous review's failure signature (P2: review reuse)
        for _step in range(4 * (repair_limit + revision_limit + 3)):
            if stage == "C1":
                cases = [self.p.public[0], *self.kit.tiny, *self.kit.regression, *gate]
                self.need("C1", self.estimate(cases))
                report = self.evaluate(cand, cases, f"C1-{self.st['counters'].get('C1', 0) + 1}", reuse=True)
                review = self.reuse_review("C1", last.get("C1"), report, cand, cases=cases) or self.review(
                    "C1", a5.review_first_run, self.p, self.kit, self.reviewed, cand, report, self.ctx,
                    cases=gate, subject=cand.id, author=cand.origin if repair else "A2", artifact=cand)
                verdict = review.decision  # A5's own (a reused review is A5's earlier REVISE)
                review = self.enforce_blocking(review, report)
                last["C1"] = self.review_memo(review, report, cand=cand, cases=cases, checkpoint="C1",
                                                decision=verdict)
                self.learn(cand, report, stage="C1", label=f"C1-{self.st['counters'].get('C1', 0)}", review=review)
                self.route_feedback(review, "C1")
                if review.decision == PASS or (review.decision == HOLD and self.C1_HOLD_ADVANCES):
                    if review.decision == HOLD:
                        self.event("C1", "hold", why="continuing to C2 with the untested assumptions carried")
                    stage = "C2"
                    continue
                if review.decision == HOLD and not self.owners(review):
                    self.held(cand, review)
                    return frozen
            else:
                cases = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress, *gate]
                self.need("C2", self.estimate(cases))
                report = self.evaluate(cand, cases, f"C2-{self.st['counters'].get('C2', 0) + 1}", reuse=True)
                review = self.reuse_review("C2", last.get("C2"), report, cand, cases=cases) or self.review(
                    "C2", a5.review_baseline, self.p, self.kit, self.reviewed, cand, report, self.ctx,
                    cases=gate, subject=cand.id, author=cand.origin if repair else "A2", artifact=cand)
                verdict = review.decision  # A5's own (a reused review is A5's earlier REVISE)
                review = self.enforce_blocking(review, report)
                last["C2"] = self.review_memo(review, report, cand=cand, cases=cases, checkpoint="C2",
                                                decision=verdict)
                self.learn(cand, report, stage="C2", label=f"C2-{self.st['counters'].get('C2', 0)}", review=review)
                disclosed = [n for n in (review.evidence.get("disclosed") or []) if isinstance(n, str)]
                if disclosed:
                    self.disclose(disclosed)
                if review.decision == PASS:
                    self.freeze(cand, review, why=f"C2 PASS after failure-driven repair ({repair})" if repair else None)
                    frozen = True
                    record = self.release(grace=not repair)
                    if record["passed"] or record.get("deferred"):  # a paired track: C5 waits for the one winner
                        return True
                    if record.get("outcome") == "hold":  # incomplete verification is nobody's defect: no repair
                        self.event("C5", "held", why=f"baseline {cand.id} stays the unreleased incumbent: {record['why'][:300]}")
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
                if hit and repair is None and not frozen and self.line_ready(report):
                    # P1-a: the repeated failure is on blocking cases that keep defeating solvers: no fresh build
                    # of this method and no method switch first; the feasibility-repair line takes over
                    self.event("method", "feasibility line", why=f"same failure repeated on blocking case(s) "
                               f"{self.blocking_failures(report)[:6]}; leaving {method.name} for the feasibility-repair "
                               "line instead of a fresh build")
                    return frozen
                if hit or repairs >= repair_limit:
                    why = "same failure repeated" if hit else f"{repairs} repairs used"
                    if rebuilds >= 1 or frozen:
                        # plan task 4: the unresolved attempt is recorded even though a method switch follows
                        self.note_attempt(repair, {"method switch"}, cand, review, report)
                        self.event("method", "switch", why=f"{why}; leaving {method.name}")
                        return frozen
                    rebuilds += 1
                    repairs = 0
                    seen.clear()
                    self.event("method", "back to the reviewed model", why=f"{why}; fresh build of {method.name} "
                               f"from formulation v{self.reviewed.version}")
                    new = self.build(method, how="rebuild")
                    if new is None:
                        return frozen
                    stage = "C1"
                    break
                owners = self.owners(review) or {"A2"}
                self.note_attempt(repair, owners, cand, review, report)
                if "A1" in owners and revisions < revision_limit and not frozen:
                    revisions += 1
                    try:
                        revised = self.revise(self.reviewed, review)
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
                        new = self.repair(cand, review, report, how="revision") if "A2" in owners else \
                            self.build(method, how="revision")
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

    # ----------------------------------------------------------------- feasibility-repair line (reviewer item P1-a)

    def feasibility_trigger(self) -> dict | None:
        """The trigger rule of the feasibility-repair line. It holds when ALL of:
          1. [repair] feasibility is on and fewer than [repair] lines lines ran in this run;
          2. the problem has no eligible incumbent (the registry's view of this key; a paired track whose pinned
             incumbent is CURRENTLY eligible never: its incumbent copy is its own starting point. Plan task 2: a pin
             suspended since launch no longer suppresses the line, though the launch record still names it);
          3. a known-feasible blocking regression case of the kit (planted or verified witness: the registry's suite,
             A6 defeats, A5's reproduced witnesses) has been failed by at least [repair] defeated_by (2) DISTINCT solver
             hashes, counting, per input (SHA-256 of its bytes, whatever its name): the registry's failed_by records
             (earlier runs, replays, qualifications; never those the open sibling track of a paired run wrote), the
             active fallback designation's unresolved blocking failures, and the failure history of this and earlier
             runs (fora.lessons: every candidate of every method, repair and fresh build).
        Returns {"cases", "defeated_by" (case -> distinct hashes), "sources", "why"} or None."""
        if not self._flag("feasibility", True) or self.kit is None or self.reviewed is None:
            return None
        if len(self.st.get("feasibility_lines") or []) >= self._setting("lines", 2):
            return None
        if self.paired_mode and self.pin.get("sha256") and self.pin_eligible():
            return None
        settings = self.ctx.settings
        try:
            if registry.view(settings, self.key).get("incumbent"):
                return None
        except Exception:  # noqa: BLE001 - an unreadable registry proves nothing about an incumbent
            return None
        blocking = [c for c in self.kit.regression if feasibility.blocks(c)]
        if not blocking:
            return None
        ident = {c.name: self._input(c.path)[0] for c in blocking}
        hashes: dict[str, set] = {}
        sources: dict[str, set] = {}

        def add(key: str | None, shas, source: str) -> None:
            shas = {s for s in shas if s}
            if key and shas:
                hashes.setdefault(key, set()).update(shas)
                sources.setdefault(key, set()).add(source)

        try:
            suite = registry.regression_suite(settings, self.key)
            paths = {c.name: c.path for c in suite["cases"]}
            rows = registry.regression_rows(settings, self.key)
            by_name = {}
            for row in rows:
                key = self._input(paths.get(row.get("name")))[0]
                by_name[row.get("name")] = key
                add(key, [f.get("sha256") for f in row.get("failed_by") or [] if not self.sibling_record(f.get("actor"))],
                    "registry failed_by")
            designated = registry.fallback(settings, self.key)
            if designated:
                named = re.findall(r"reg-[0-9a-f]{12}", " ".join(map(str, designated.get("unresolved") or [])))
                for name in named:
                    add(by_name.get(name), [designated.get("sha256")], "fallback designation")
        except Exception as error:  # noqa: BLE001 - the history alone may still trigger
            self.ctx.log(f"feasibility trigger: registry evidence unreadable: {type(error).__name__}: {error}")
        for key, row in lessons.defeats(lessons.entries(self.ctx.run_dir)).items():
            add(None if key.startswith("name:") else key, row["hashes"], "failure history")
        threshold = max(1, self._setting("defeated_by", 2))
        repeated = {c.name: len(hashes.get(ident[c.name], ())) for c in blocking
                    if ident[c.name] and len(hashes.get(ident[c.name], ())) >= threshold}
        if not repeated:
            return None
        used = sorted({s for c in repeated for s in sources.get(ident[c], ())})
        why = (f"no eligible incumbent, and blocking case(s) {sorted(repeated)[:6]} defeated "
               f"{max(repeated.values())} distinct solver(s) (threshold {threshold}; {', '.join(used)})")
        return {"cases": sorted(repeated), "defeated_by": repeated, "sources": used, "why": why}

    def sibling_record(self, actor: str | None) -> bool:
        """Whether a registry record was written by the OPEN sibling track of this paired run (its actor or run key
        lies under this paired run's folder and is not this track): a track never reads its sibling's history while
        the experiment runs. False outside paired runs."""
        if not self.paired_mode or not actor:
            return False
        mine = self.run_key
        if "/" not in mine:
            return False
        text = str(actor)
        text = text.split(" ", 1)[1] if text.startswith("coordinator ") else text
        return text.startswith(mine.rsplit("/", 1)[0] + "/") and text != mine

    def pin_eligible(self) -> bool:
        """Plan task 2: whether the pinned incumbent is eligible NOW (the registry's current view: the incumbent or an
        eligible hash, and suspended neither at its qualification nor since). The launch record keeps naming a pin
        that a track or a check suspended later; only a currently eligible pin is the track's own starting point and
        suppresses the feasibility-repair line. An unreadable registry: the pin as recorded (eligible)."""
        sha = self.pin.get("sha256")
        if not sha or self.pin.get("suspended"):
            return False
        try:
            view = registry.view(self.ctx.settings, self.key)
        except Exception:  # noqa: BLE001 - an unreadable registry proves nothing against the pin
            return True
        return sha not in (view.get("suspended") or {}) and (sha == view.get("incumbent")
                                                              or sha in (view.get("eligible") or []))

    def line_ready(self, report: Report) -> bool:
        """develop()'s hand-over test: the report fails a blocking case and the trigger holds."""
        try:
            return bool(self.blocking_failures(report)) and self.feasibility_trigger() is not None
        except Exception:  # noqa: BLE001
            return False

    def line_cases(self) -> list[Case]:
        """What the line must pass deterministically: every public case, A5's tiny cases, every known-feasible
        regression case and the gate (the scale ladder's case included). Never a sealed case: C2 runs those."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        cases = [*self.p.public, *kit.tiny, *[c for c in kit.regression if feasibility.blocks(c)],
                 *self.gate_cases()]
        return list({c.name: c for c in cases}.values())

    PASSED, FAILED, UNKNOWN = "pass", "fail", "unknown"  # a line case's per-input outcome (plan task 4)

    def line_outcomes(self, report: Report, cases: list[Case]) -> dict[str, str]:
        """Plan task 4: the outcome of every line case, per input: "unknown" when no row measured the solver (a missing
        row, a checker error, a host interruption: selection.measured), "fail" when it did not answer feasibly (any
        failed status, or on a known-feasible case a feasibility failure the checker let through: empty or near-empty
        decisions, fora.feasibility.classify), else "pass" (a quality gap is no failure here)."""
        rows = {r.case: r for r in report.results}
        out = {}
        for case in cases:
            row = rows.get(case.name)
            if row is None or not selection.measured(row):
                out[case.name] = self.UNKNOWN
                continue
            klass = feasibility.classify(row, case, direction=self.p.direction)["class"]
            bad = not row.ok or (feasibility.known_feasible(case) and feasibility.is_feasibility_failure(klass))
            out[case.name] = self.FAILED if bad else self.PASSED
        return out

    def line_failures(self, report: Report, cases: list[Case] | None = None) -> list[str]:
        """The line's open cases: every line case not measured as passing (a failure or no measurement), the
        known-feasible blocking regression cases first."""
        cases = list(cases) if cases is not None else self.line_cases()
        out = self.line_outcomes(report, cases)
        blocking = [c.name for c in cases if out[c.name] != self.PASSED and c.kind == REGRESSION
                    and feasibility.known_feasible(c)]
        return [*blocking, *[c.name for c in cases if out[c.name] != self.PASSED and c.name not in blocking]]

    def line_rank(self, outcomes: dict[str, str], cases: list[Case]) -> tuple:
        """Larger is better (plan task 4): fewer public and tiny cases not passing, then fewer DISTINCT confirmed
        blockers (known-feasible regression cases not passing, counted once per input content), then fewer remaining
        failures. An unknown outcome never counts as passing."""
        kinds = {c.name: c.kind for c in cases}
        index = {c.name: c for c in cases}
        bad = [n for n in outcomes if outcomes[n] != self.PASSED]
        guarded = [n for n in bad if kinds.get(n) in (PUBLIC, TINY)]
        blocking = [n for n in bad if kinds.get(n) == REGRESSION and feasibility.known_feasible(index.get(n))]
        distinct = {self._input(index[n].path)[0] or f"name:{n}" for n in blocking}
        rest = [n for n in bad if n not in guarded and n not in blocking]
        return (-len(guarded), -len(distinct), -len(rest))

    def line_compare(self, before: dict[str, str], after: dict[str, str], cases: list[Case]) -> dict:
        """Whether a repair replaces the line's best (plan task 4), per input: {"kept", "why", "fixed", "broke",
        "unknown"}. Never kept while a line case is still unmeasured after the retries (a checker error is neither a
        fix nor a failure: the last measured parent stays), nor when it breaks a public or tiny case that passed
        (whatever the counts say); otherwise kept when line_rank improves."""
        kinds = {c.name: c.kind for c in cases}
        unknown = [n for n in after if after[n] == self.UNKNOWN]
        fixed = [n for n in after if after[n] == self.PASSED and before.get(n) != self.PASSED]
        broke = [n for n in after if after[n] == self.FAILED and before.get(n) == self.PASSED]
        out = {"fixed": fixed, "broke": broke, "unknown": unknown, "kept": False}
        if unknown:
            return out | {"why": f"unresolved: {unknown[:6]} not measured after [repair] retries (a checker error, a "
                                 "missing row or a host interruption): no progress; the last measured parent stays"}
        guarded = [n for n in broke if kinds.get(n) in (PUBLIC, TINY)]
        if guarded:
            return out | {"why": f"breaks previously passing case(s) {guarded}" + (f" while fixing {fixed[:6]}"
                                                                                   if fixed else "")}
        if self.line_rank(after, cases) > self.line_rank(before, cases):
            return out | {"kept": True, "why": f"fixes {fixed[:6]}" + (f", breaks {broke[:6]}" if broke else "")}
        return out | {"why": "no fewer open cases" + (f": fixes {fixed[:6]} but breaks {broke[:6]}" if broke else "")}

    def line_measure(self, cand: Candidate, cases: list[Case], label: str) -> Report:
        """Plan task 4: the line's measurement of `cand` on `cases` (evidence reuse), then every case without a
        measurement (a missing row, a checker error, a host interruption) run again, up to [repair] retries times
        (never from stored evidence), BEFORE anything is compared; a measured row replaces an unknown one."""
        report = self.evaluate(cand, cases, label, reuse=True)
        for attempt in range(1, max(0, self._setting("retries", 2)) + 1):
            out = self.line_outcomes(report, cases)
            todo = [c for c in cases if out[c.name] == self.UNKNOWN]
            if not todo:
                break
            again = {r.case: r for r in self.evaluate(cand, todo, f"{label}-retry{attempt}").results
                     if selection.measured(r)}
            rows = {r.case: r for r in report.results}
            report = Report([r for r in (again.get(c.name) or rows.get(c.name) for c in cases) if r is not None])
        return report

    def line_details(self, report: Report, cases: list[Case]) -> list[str]:
        """One compact line per open visible case (fora.failures: termination, elapsed, memory, sizes, the time to
        the first validated answer, the checker's first line): what an attempt's record and A2's next prompt keep."""
        from fora import failures as details

        index = {c.name: c for c in cases}
        shareable = self._shareable()
        rows = {r.case: r for r in self.visible(report).results}
        return [details.compact(details.detail(rows[n], index.get(n)), show_target=False)
                for n in self.line_failures(report, cases)
                if n in rows and n in shareable][:8]

    def line_attribution(self, cand: Candidate, report: Report, cases: list[Case]) -> dict:
        """Plan task 4: which part of the seed its failures belong to, by ablation where one is possible: its A4 module
        (the failures disappear without it) or its evolved code (the frozen baseline it came from passes them;
        attribute()); else by what the failing runs show: no complete answer in time (empty, timeout, crash, memory,
        no or invalid output: the construction) or a complete answer the checker rejects (the formulation or the
        validation of a constraint). {"component", "owner", "classes", "evidence"}; {} when nothing fails."""
        out = self.line_outcomes(report, cases)
        failing = [c for c in cases if out[c.name] == self.FAILED]
        if not failing:
            return {}
        rows = {r.case: r for r in report.results}
        classes = Counter(feasibility.classify(rows[c.name], c, direction=self.p.direction)["class"] or rows[c.name].status
                          for c in failing if c.name in rows)
        found = {"classes": dict(classes)}
        try:
            owner, _start = self.attribute(cand, failing) if (cand.strengthening or "A3" in (cand.origin or "")
                                                             or (cand.metrics or {}).get("decomposition")) \
                else ("A1/A2", cand)
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001 - attribution is advice, never a gate
            owner = "A1/A2"
            found["ablation_error"] = f"{type(error).__name__}: {error}"
        if owner == "A4" and (cand.metrics or {}).get("decomposition") and not cand.strengthening:
            return found | {"owner": "A4", "component": "mathematical component (decomposition)",
                            "evidence": "the failures disappear in its parent, without the integrated decomposition "
                                        "guidance (ablation)"}
        if owner == "A4":
            return found | {"owner": "A4", "component": "mathematical component",
                            "evidence": "the failures disappear without its A4 module (ablation)"}
        if owner == "A3":
            return found | {"owner": "A3", "component": "evolved code",
                            "evidence": "the frozen baseline it evolved from passes these cases (ablation)"}
        construction = sum(v for k, v in classes.items() if k in (feasibility.EMPTY, *feasibility.NO_ANSWER))
        if construction >= sum(classes.values()) - construction:
            return found | {"owner": "A2", "component": "construction",
                            "evidence": "no complete, validated answer within the limit on most failing cases "
                                        f"({dict(classes)})"}
        return found | {"owner": "A1/A2", "component": "formulation or constraint validation",
                        "evidence": f"complete answers the published checker rejects ({dict(classes)}): check the "
                                    "constraint requirements its messages name"}

    def seed_permission(self, sha: str) -> tuple[bool, str]:
        """(allowed, why not) for a registry record as a seed of the line. Outside tracks any record may seed it;
        inside a track (paired or not) only one whose recorded authorship (registry.authorship: the import's, the
        designation's lineage, a backfilled attachment) is known and of this track's author family, so a track never
        develops another model family's code (the experiment's authorship and review independence)."""
        if not self.track and not self.paired_mode:
            return True, ""
        try:
            found = registry.authorship(self.ctx.settings, self.key, sha)
        except Exception as error:  # noqa: BLE001
            return False, f"its authorship cannot be read ({type(error).__name__})"
        mine = {config.family(m) for m in self._models("a2")}
        families = set(found.get("families") or [])
        if found.get("status") != "known" or not families:
            return False, "its authorship is unknown: a track never develops code of unestablished authorship"
        if not families <= mine:
            return False, (f"written by the {sorted(families)} family ({found.get('models')}); this track writes "
                           f"{sorted(mine)}: another family's code is never developed here")
        return True, ""

    def seed_allowed(self, sha: str) -> bool:
        return self.seed_permission(sha)[0]

    def registry_parent(self, sha: str) -> dict:
        """The editable source of a registry record as a repair parent (plan task 2): {"cand", "exact" (the recorded
        bytes, kept when the source composes to other bytes under the current harness: an older loader or a foreign
        wrapper), "format", "source", "why"}, "cand" None when nothing reproduces the exact bytes. Its recorded
        parent/candidate.json counts only when it reproduces the recorded bytes with one of engine.LOADERS; else the
        body recovered by the wrapper table (fora.wrappers.recognize, the exact byte sequence and SHA-256 reproduced);
        else none (an unknown format: replay only, or A2's recorded migration)."""
        settings = self.ctx.settings
        try:
            data = registry.solver_bytes(settings, self.key, sha)
            text = data.decode()
        except (OSError, UnicodeDecodeError, registry.Refused) as error:
            return {"cand": None, "why": f"its bytes cannot be read: {type(error).__name__}: {error}"}
        info = (registry.record(settings, self.key, sha) or {}).get("info") or {}
        why = []
        path = registry.record_dir(settings, self.key, sha) / "parent" / "candidate.json"
        if path.is_file():
            try:
                cand = Candidate.from_dict(json.loads(path.read_text()))
            except (OSError, ValueError, TypeError) as error:
                cand = None
                why.append(f"its recorded candidate is unreadable ({type(error).__name__})")
            if cand is not None and engine.has_loader(cand.solver):
                why.append("its recorded candidate already holds a loader")
            elif cand is not None:
                loader = next((n for n in engine.LOADERS
                               if engine.compose(cand.solver, cand.strengthening, loader=n) == text), None)
                if loader is not None:
                    return {"cand": cand, "exact": None if loader == "current" else text, "source": "recorded candidate",
                            "format": f"fora-{engine.loader_version(loader)}",
                            "why": f"its recorded candidate reproduces the bytes with the {loader} loader"}
                why.append("its recorded candidate reproduces the recorded bytes with none of the known loaders")
        found = wrappers.recognize(data, sha256=sha)
        if found["outcome"] != wrappers.RECOGNIZED:
            return {"cand": None, "why": "; ".join([*why, found["why"]])}
        cand = Candidate(solver=found["source"], origin=str(info.get("origin") or "A2"),
                         method=str(info.get("method") or "historical version"), parent=sha[:12],
                         notes=f"recovered mechanically from registry record {sha[:12]} ({found['format']}, wrapper "
                               f"table v{found['table']}): its exact bytes are measured; a repair is a NEW candidate")
        exact = None if engine.compose(cand.solver, cand.strengthening) == text else text
        return {"cand": cand, "exact": exact, "source": "recovered body", "format": found["format"], "why": found["why"]}

    def registry_candidate(self, sha: str) -> Candidate | None:
        """The editable source of a registry record (registry_parent), None when nothing reproduces its bytes."""
        return self.registry_parent(sha)["cand"]

    def seed_records(self, used: set[str]) -> tuple[list[dict], list[dict]]:
        """Plan task 2: the registry parents a line may start from, in the order they are considered: the key's
        fallback designation, its eligible records (newest first), then every other record (failed and suspended
        versions, for repair, and archived ones) by fewer recorded failures on the current suite. Each one must be
        allowed here (seed_permission: the author-family rule inside tracks), not written by the open sibling track,
        not used by an earlier line and recoverable (registry_parent); at most [repair] seed_records are taken.
        Returns (items {"cand", "exact", "sha256", "source"}, excluded [{"sha256", "source", "why"}])."""
        settings = self.ctx.settings
        try:
            view = registry.view(settings, self.key)
            designated = registry.fallback(settings, self.key) or {}
            shas = registry.records(settings, self.key)
            eligible = [sha for sha, _ in registry.eligible(settings, self.key)]
            failed = {sha: len(registry.failures(settings, self.key, sha)) for sha in shas}
        except Exception as error:  # noqa: BLE001 - this run's candidates may still seed the line
            return [], [{"sha256": None, "source": "registry", "why": f"the registry could not be read: "
                                                                    f"{type(error).__name__}: {error}"}]
        order = [s for s in dict.fromkeys([designated.get("sha256"), *eligible,
                                           *sorted(shas, key=lambda s: failed.get(s, 0))]) if s and s in failed]
        limit = max(0, self._setting("seed_records", 4))
        items, excluded = [], []
        for sha in order:
            label = ("the registry's fallback designation" if sha == designated.get("sha256") else
                     "an eligible record" if sha in eligible else "a suspended record" if sha in view["suspended"]
                     else "a record with recorded failures" if failed.get(sha) else "a registry record")
            info = (registry.record(settings, self.key, sha) or {}).get("info") or {}
            allowed, why = self.seed_permission(sha)
            if sha in used:
                why = "an earlier line started from it or ended with it"
            elif self.sibling_record(info.get("run")):
                why = f"made by the open sibling track ({info.get('run')})"
            elif allowed and len(items) >= limit:
                why = f"beyond the [repair] seed_records bound ({limit})"
            elif allowed:
                parent = self.registry_parent(sha)
                if parent["cand"] is None:
                    why = f"not recoverable: {parent['why']}"
                else:
                    tier = f", tier {designated.get('tier')}" if sha == designated.get("sha256") else ""
                    items.append({"cand": parent["cand"], "exact": parent.get("exact"), "sha256": sha,
                                  "source": f"{label} {sha[:12]} ({parent['format']}{tier})"})
                    continue
            excluded.append({"sha256": sha, "source": label, "why": why})
        return items, excluded

    def feasibility_seed(self, trigger: dict, line: int) -> dict | None:
        """The strongest available COMPATIBLE implementation (plan task 2): this run's runnable candidates (newest first,
        at most [fallback] contenders) and the registry's parents (seed_records: the designation, eligible records,
        failed and suspended versions, each allowed here and recoverable, its exact recorded bytes measured), measured
        on the line's cases (matched visible evidence; evidence reuse; unknown rows retried, line_measure) and ranked
        by seed_rank (public and tiny cases, distinct confirmed blockers, remaining failures, then quality on the
        cases passed, then the order considered). Deduplicated by exact bytes and by editable source; a seed an earlier line started from, or
        ended with, is not used again; a track never takes its open sibling's records. Every exclusion is kept with
        its reason (self.last_seed_search and the line record). Returns {"cand", "source", "sha256", "report",
        "ranking", "excluded"} or None (then method development, i.e. a fresh construction, goes on)."""
        used = {x for entry in self.st.get("feasibility_lines") or []
                for x in ((entry.get("seed") or {}).get("sha256"), entry.get("best_sha256")) if x}
        contenders: list[dict] = []
        limit = max(1, int(self.fallback_settings.get("contenders", 4)))
        for entry in list(reversed(self.st.get("candidates") or []))[:limit]:
            try:
                contenders.append({"cand": self.candidate(entry), "source": f"this run's {entry.get('source')} "
                                                                             f"{entry.get('id')}"})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        records, excluded = self.seed_records(used)
        contenders += records
        seen, ids, unique = {}, {}, []
        for item in contenders:
            cand = item["cand"]
            sha = item.get("sha256") or self.exact_sha(cand)
            if sha in used:
                excluded.append({"sha256": sha, "source": item["source"], "why": "an earlier line started from it or "
                                                                               "ended with it"})
            elif sha in seen:
                excluded.append({"sha256": sha, "source": item["source"], "why": f"the same bytes as {seen[sha]}"})
            elif cand.id in ids:
                excluded.append({"sha256": sha, "source": item["source"],
                                 "why": f"the same editable source as {ids[cand.id]} (only the fixed harness differs)"})
            else:
                seen[sha], ids[cand.id] = item["source"], item["source"]
                unique.append(item | {"sha256": sha})
        self.last_seed_search = {"time": _now(), "line": line, "considered": [i["source"] for i in unique],
                                 "excluded": excluded}
        if not unique:
            return None
        cases = self.line_cases()
        rows = []
        for order, item in enumerate(unique):
            if item.get("exact"):  # measured as recorded: its evidence matches the registry's failure records
                self.exact[item["cand"].id] = item["exact"]
            self.need("feasibility line seed", self.estimate(cases))
            report = self.line_measure(item["cand"], cases, f"line{line}-seed")
            rows.append((self.seed_rank(report, cases, order), item, report))
        rows.sort(key=lambda t: t[0], reverse=True)
        _rank, item, report = rows[0]
        for _r, other, _rep in rows[1:]:  # only the seed keeps its recorded bytes
            if other.get("exact") and other["cand"].id != item["cand"].id:
                self.exact.pop(other["cand"].id, None)
        if item.get("exact"):
            self.keep_exact(item["cand"])
        ranking = []
        for _r, i, rep in rows:
            out = self.line_outcomes(rep, cases)
            ranking.append({"candidate": i["cand"].id, "sha256": i["sha256"], "source": i["source"],
                            "public_failed": [c.name for c in cases if c.kind == PUBLIC and out[c.name] != self.PASSED],
                            "blocking": -self.line_rank(out, cases)[1],
                            "failed": sum(1 for v in out.values() if v != self.PASSED)})
        return {"cand": item["cand"], "source": item["source"], "sha256": item["sha256"], "report": report,
                "ranking": ranking, "excluded": excluded}

    def seed_rank(self, report: Report, cases: list[Case], order: int) -> tuple:
        """A seed's rank on the matched line cases (plan task 2, on task 4's per-input evidence), larger is better:
        line_rank (public and tiny cases not passing, distinct confirmed blockers, remaining failures; an unmeasured
        case never counts as passing), then the mean official score against the known witnesses on the cases it passes
        (quality, only between seeds that are equally feasible), then the order considered (this run's newest
        candidates first, then the registry's parents in seed_records order). The line's own rule, independent of
        fora.fallback's ranking."""
        out = self.line_outcomes(report, cases)
        rows = {r.case: r for r in report.results}
        scores = [feasibility.classify(rows[c.name], c, direction=self.p.direction)["score"] for c in cases
                  if out[c.name] == self.PASSED and c.name in rows]
        scores = [s for s in scores if isinstance(s, (int, float))]
        quality = sum(scores) / len(scores) if scores else -1.0
        return (self.line_rank(out, cases), quality, -order)

    def keep_exact(self, cand: Candidate) -> None:
        """Remember that `cand` stands for exact recorded bytes (a registry seed): its solutions/<id>/solve.py holds them
        and state.json "exact_bytes" names their SHA-256, so a later process (a resume, the next phase) measures and
        releases the same bytes (_load_exact)."""
        text = self.exact.get(cand.id)
        if not text:
            return
        self.store(cand)
        with self.lock:
            self.st.setdefault("exact_bytes", {})[cand.id] = releases.sha256(text)
        self.save()

    def _load_exact(self) -> dict[str, str]:
        """The exact bytes this run kept for its candidates (keep_exact), when their stored copy still hashes right."""
        out = {}
        for cid, sha in (self.st.get("exact_bytes") or {}).items():
            try:
                text = (self.ctx.run_dir / "solutions" / str(cid) / "solve.py").read_text()
            except OSError:
                continue
            if releases.sha256(text) == sha:
                out[str(cid)] = text
        return out

    def line_method(self, cand: Candidate) -> Method:
        return next((m for m in (self.reviewed.methods if self.reviewed else []) if m.name == cand.method), None) or \
            Method(name=cand.method or "feasibility repair", family="", plan="", applies="", resources="",
                   reproducible="", experiment="", uses_mip=cand.uses_mip)

    def feasibility_repair(self, cand: Candidate, report: Report, failing: list[str], seed: str, *,
                           attempts: list[dict] = (), attribution: dict | None = None) -> Candidate | None:
        """One A2 feasibility repair (a2.repair_feasibility): the failing cases (visible kinds only) with their sizes,
        outcomes and the checker's messages, the line's earlier attempts (what each fixed, broke or left unmeasured)
        and the ablation's attribution; the failure history rides in A2's prompt."""
        index = {c.name: c for c in self.line_cases()}
        shareable = self._shareable()
        shown = [index[n] for n in failing if n in index and n in shareable]
        try:
            new = self.author("a2", lambda ctx, start: a2.repair_feasibility(
                self.p, self.reviewed, start, ctx, self.visible(report), failing=shown, gate=self.gate_cases(), seed=seed,
                attempts=list(attempts), attribution=attribution), start=cand)
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("A2", "feasibility repair failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return None
        self.event("A2", "feasibility repair", why=f"{cand.id} -> {new.id}" + self._gate_note(new))
        self.made.setdefault(new.id, "feasibility repair")
        self.note_candidate(new, "feasibility repair")
        return new

    def try_feasibility_line(self, when: str) -> bool:
        """Run the feasibility-repair line when its trigger holds (feasibility_trigger) and a seed exists. True once
        a baseline is frozen."""
        trigger = self.feasibility_trigger()
        if trigger is None:
            return False
        line = len(self.st.get("feasibility_lines") or []) + 1
        seed = self.feasibility_seed(trigger, line)
        if seed is None:
            excluded = list(self.last_seed_search.get("excluded") or [])
            reasons = "; ".join(f"{str(e.get('sha256') or '')[:12]} ({e.get('source')}): {e.get('why')}"
                                for e in excluded[:8])
            with self.lock:
                self.st.setdefault("feasibility_seed_searches", []).append(
                    {"time": _now(), "when": when, "trigger": trigger.get("why"), "excluded": excluded[:20]})
            self.event("repair", "feasibility line: no seed", why=f"{when}: {trigger['why']}; no compatible solver to "
                       "start from" + (f"; excluded: {reasons}" if reasons else " (none of this run, no registry "
                                       "record)") + ": method development (a fresh construction) goes on")
            return False
        return self.feasibility_line(trigger, seed, when, line)

    def feasibility_line(self, trigger: dict, seed: dict, when: str, line: int) -> bool:
        """Reviewer item P1-a: a dedicated feasibility repair of a problem that keeps failing the same blocking cases,
        seeded from the strongest available implementation (feasibility_seed). Its only goal: the seed passes every
        line case (public, tiny, known-feasible regression, gate) without breaking a public or tiny case. Up to [repair]
        attempts A2 feasibility repairs, each of the line's BEST candidate so far, given the failing cases' sizes, the
        checker's messages, the line's earlier attempts, the ablation's attribution and the failure history.
        Plan task 4: every attempt is measured per input (line_measure: unknown rows retried first) and compared with
        the best per input (line_compare: never kept while a case is unmeasured, nor when it breaks a public or tiny
        case that passed; then distinct confirmed blockers, then remaining failures); every attempt is recorded with
        its per-input outcomes, what it fixed and broke and why it was (not) kept, an unmeasured one is routed to the
        evaluator ("infrastructure") and the attempt that fixed most without being kept is kept apart ("partial").
        Deterministic evidence decides each step (no A5 call). Once the best passes every line case it goes through
        the normal C2 (develop from it: A5's review, public, tiny, regression, stress and gate cases), freeze and
        release. Recorded in state.json "feasibility_lines" and the failure history. True once a baseline is frozen."""
        cand, report = seed["cand"], seed["report"]
        cases = self.line_cases()
        best_out = self.line_outcomes(report, cases)
        attribution = self.line_attribution(cand, report, cases)
        entry = {"time": _now(), "line": line, "when": when, "trigger": trigger,
                 "seed": {"candidate": cand.id, "sha256": seed["sha256"], "source": seed["source"], "method": cand.method,
                          "ranking": seed["ranking"][:6], "excluded": list(seed.get("excluded") or [])[:20],
                          "outcomes": best_out},
                 "cases": [c.name for c in cases], "attribution": attribution, "attempts": [], "outcome": "running"}
        with self.lock:
            self.st.setdefault("feasibility_lines", []).append(entry)
        self.event("repair", "feasibility line", why=f"line {line} ({when}): {trigger['why']}; seed {cand.id} from "
                   f"{seed['source']} fails {self.line_failures(report, cases)[:6]}"
                   + (f"; attributed to the {attribution['component']}" if attribution.get("component") else ""))
        self.made.setdefault(cand.id, self.made.get(cand.id) or "seed")
        self.learn(cand, report, stage="line", label=f"line{line}-seed")
        best, best_report = cand, report
        note = f"seed of feasibility-repair line {line}: {seed['source']}"
        for attempt in range(1, max(0, self._setting("attempts", 4)) + 1):
            failing = self.line_failures(best_report, cases)
            if not failing:
                break
            if self.ctx.budget.left("a2") <= 0:
                entry["stopped"] = "no A2 call left"
                break
            new = self.feasibility_repair(best, best_report, failing, note if best is cand else
                                          f"the best repair of feasibility-repair line {line} so far",
                                          attempts=entry["attempts"], attribution=attribution)
            row = {"attempt": attempt, "parent": best.id, "failing_before": failing[:12]}
            if new is None:
                entry["attempts"].append(row | {"candidate": None, "kept": False,
                                                "why": "A2 returned no runnable candidate"})
                self.save()
                continue
            self.need("feasibility line", self.estimate(cases))
            report = self.line_measure(new, cases, f"line{line}-{attempt}")
            self.learn(new, report, stage="line", label=f"line{line}-{attempt}")
            out = self.line_outcomes(report, cases)
            verdict = self.line_compare(best_out, out, cases)
            entry["attempts"].append(row | {"candidate": new.id, "sha256": self.exact_sha(new), "outcomes": out,
                                            "failing": self.line_failures(report, cases)[:12],
                                            "blocking": self.blocking_failures(report)[:12],
                                            "details": self.line_details(report, cases)} | verdict)
            if verdict["unknown"]:
                rows = {r.case: r for r in report.results}
                statuses = {n: (rows[n].status if n in rows else "missing") for n in verdict["unknown"]}
                entry.setdefault("infrastructure", []).append({"attempt": attempt, "candidate": new.id,
                                                               "cases": verdict["unknown"], "statuses": statuses})
                self.event("evaluator", "infrastructure failure", why=f"line {line} attempt {attempt}: no measurement "
                           f"of {verdict['unknown'][:6]} for {new.id} after [repair] retries ({statuses}): not the "
                           f"solver's failure; the last measured parent {best.id} stays")
            if verdict["kept"]:
                best, best_report, best_out = new, report, out
            elif verdict["fixed"] and len(verdict["fixed"]) > len((entry.get("partial") or {}).get("fixed") or []):
                entry["partial"] = {"attempt": attempt, "candidate": new.id, "fixed": verdict["fixed"],
                                    "broke": verdict["broke"], "unknown": verdict["unknown"], "why": verdict["why"]}
            self.save()
        failing = self.line_failures(best_report, cases)
        entry |= {"best": best.id, "best_sha256": self.exact_sha(best), "failing": failing[:12]}
        if failing:
            entry["outcome"] = "unresolved"
            entry["finished"] = _now()
            self.event("repair", "feasibility line unresolved", why=f"line {line}: best {best.id} still fails "
                       f"{failing[:6]} after {len(entry['attempts'])} attempt(s); method development continues")
            self.save()
            return False
        entry["outcome"] = "verifying"
        self.event("repair", "feasibility line passed", why=f"line {line}: {best.id} passes every public, tiny, "
                   f"known-feasible regression and gate case ({len(cases)}): C2 next")
        self.save()
        frozen = self.develop(self.line_method(best), start=best)
        entry["outcome"] = "frozen" if frozen else "not verified at C2"
        entry["finished"] = _now()
        self.save()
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

    def freeze(self, cand: Candidate, review: Review, why: str | None = None) -> None:
        previous = self.st.get("incumbent")
        entry = self.entry(cand, verified=True, released=False, checkpoint="C2", review_record=self.last_record,
                           untested=review.untested[:10], why=why or "C2 PASS: frozen baseline")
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

    @property
    def improvable(self) -> bool:
        """Whether the improve phase has a starting point."""
        return bool(self.st.get("incumbent") or (self.paired_mode and self.pin.get("sha256")))

    def improve_phase(self) -> dict:
        self.begin("improve")
        if not self.protocol_gate():
            self.end()
            return self.st
        try:
            if not self.improvable:
                self.unresolved("no verified baseline to improve")
                if self.paired_mode:
                    self.close_track()
                else:
                    self.ensure_solver()  # decision 3: the guaranteed chain instead of "unresolved"
                return self.st
            if self.kit is None:
                self.kit = Kit(invariants=[], verifier="", tiny=[], stress=[], notes="no kit recorded")
            self.merge_regressions()  # issue 18: a new process per phase resumes with the registry's regressions
            self.dev_deadline()
            try:
                if self.paired_mode:
                    self._paired_body()
                else:
                    self._improve_body()
            except BudgetExceeded as error:
                self.event("budget", "stop", why=f"{error}; verifying the incumbent")
            except Exception as error:
                self.event("error", "exception", why=f"{type(error).__name__}: {error}",
                           trace=traceback.format_exc()[-3000:])
            inc = self.st.get("incumbent")
            if self.paired_mode:
                self.close_track()
            else:
                if inc and not inc.get("released") and not self.release_tried(inc["id"]):
                    self.release(grace=True)  # the last verified version has no passing release yet
                self.ensure_solver()  # decision 3: never unresolved
            return self.st
        finally:
            self.end()

    def _improve_body(self) -> None:
        p = self.p
        self.need("synthetic cases", 60)
        base = self.candidate(self.st["baseline"])
        incumbent = self.candidate(self.st["incumbent"])
        # 7. A6's datasets (and its adversarial loop against the incumbent): training data only.
        train = self.synthetic(incumbent)
        # 7b. Failure-driven repair: feasibility defeats become blocking regression cases; failures go back to
        # their author until resolved or the budget is spent (a resolved repair is the new baseline).
        self.block_defeats()
        repaired = self.repair_failures(incumbent)
        if repaired.id != incumbent.id:
            base, incumbent = self.candidate(self.st["baseline"]), repaired
        kit = self.kit
        # A5's validation suites, frozen before search; their references are the verified witness objectives,
        # fixed before any contender runs them (the frozen baseline does not run them before the comparison).
        validation = self.validation_cases(purpose="the improve phase's comparison")
        reference_cases = [*p.public, *train, *kit.tiny, *kit.regression]
        self.need("references", self.estimate(reference_cases))
        report = self.evaluate(base, reference_cases, "reference")
        references = report.objectives() | {c.name: suites.witness_objective(c) for c in validation}
        self.measured = {r.case: r.seconds for r in report.results if r.ok}
        slowest = max((r.seconds for r in report.results if r.ok and r.kind in (TRAIN, REGRESSION)), default=None)
        if slowest is not None:  # time estimate of the unseen suite cases: the slowest training or regression run
            self.measured |= {c.name: slowest for c in validation}
        known = {r.case: [r.solution] for r in report.results if r.ok and r.solution}
        self.st["references"] = references
        self.st["known"] = known
        self.event("references", "fixed", why=f"{len(references)}/{len(reference_cases) + len(validation)} cases have a "
                   f"reference ({len(validation)} from verified witnesses)")
        visible_names = {c.name for c in (*p.public, *train, *kit.tiny, *kit.regression)}  # never validation
        search_cases = [*p.public, *train]
        search_refs = {k: v for k, v in references.items() if k in {c.name for c in search_cases}}
        known_visible = {k: v for k, v in known.items() if k in visible_names}
        selection_cases = self.labelled([*p.public, *validation, *kit.tiny, *kit.regression])
        # 8. A3 and A4 in parallel from the same frozen baseline.
        evolved, modules = self.searches(base, search_cases, search_refs, known_visible, selection_cases)
        module = self.admit(base, modules, known_visible) if modules else None
        found = {"decomposition": self.admit_decomposition(base, self.proposals)} if self.proposals else {}
        # 9. Four-way comparison.  10. Selection. The suites retire with the decision; failures are disclosed after it.
        try:
            rows = self.compare(base, incumbent, evolved, module, selection_cases, references, **found)
            winner = self.choose(rows, incumbent, references)
        finally:
            self.close_suites()
        # 11. Release of a new incumbent; revert on failure.
        if winner is not None:
            self.promote(winner)

    # ----------------------------------------------------------------- paired run: two starting points (P1·4)

    LINES = track_lines.ORDER  # the starting points of a paired run's track, in their order of work (primary first)

    def _paired_body(self) -> None:
        """A paired run's track (amendment section 2): improve TWO starting points, the incumbent copy (recovered
        from the pinned registry incumbent, or migrated by A2) and the fresh solver (this track's own C0-C2
        baseline, built without seeing the incumbent). A6 probes both; A3/A4 evolve each compatible parent in its
        own folders; B/H/C/HC are compared within each parent on DEVELOPMENT cases only; A5 checks each nominee
        (C3/C4). At most one reviewed candidate per starting point is nominated. The validation suites stay sealed:
        they open once, in the common comparison after both tracks close (fora.paired.finalize).

        The line schedule (fora.track_lines): the incumbent copy's blocking check runs first and decides the primary
        line (the incumbent line whenever its parent is usable). A primary fresh line (no usable incumbent) goes
        through its failure-driven repair before the lines, as before; a secondary fresh line repairs at its turn,
        after the incumbent line, and stops where its own claim begins. Each line's window protects
        [paired] search_min_minutes for A3/A4 and holds the later lines' claims (develop_line)."""
        rec = self.st.setdefault("paired", {})
        rec.update({"experiment": (self.pin.get("experiment") or {}).get("id"),
                    "pin": {k: self.pin.get(k) for k in ("sha256", "editable", "loader", "qualified", "version")},
                    "lines": dict(rec.get("lines") or {}), "started": _now()})
        self.save()
        self.need("paired lines", 60)
        self.test_audit()
        self.lines = lines = self.paired_parents()
        self.record_lines(lines)
        self.probe_parents(lines)  # A6: TRAIN made in the baseline phase, then its adversarial loop per starting solver
        self.block_defeats()
        self.check_incumbent_line(lines["incumbent"])  # first: the incumbent copy's gates decide the primary line
        fresh = lines["fresh"]
        if lines["incumbent"].get("parent") is None and fresh.get("parent") is None:
            self.resume_fresh_build(fresh)  # the fresh build stopped for an incumbent line that proved unusable
        lead = track_lines.primary([tag for tag in self.LINES if lines[tag].get("parent") is not None])
        if lead == "fresh":  # the track's own baseline is primary: the failure-driven repair first (C5 deferred)
            self.repair_fresh(fresh)
        active = [tag for tag in self.LINES if lines[tag].get("parent") is not None]
        rec["active"] = active
        self.declare_lines(lines, active)
        self.record_lines(lines)
        for k, tag in enumerate(active):
            try:
                if tag == "fresh" and track_lines.role(tag, active) == track_lines.SECONDARY:
                    self.secondary_fresh_turn(fresh, lines)  # at its turn, bounded by the work after its check
                    if fresh.get("parent") is None:
                        fresh["budget"] = self.ended_budget("fresh", fresh, active)
                        self.event("paired", "line ended", why=f"fresh: {fresh['why'][-300:]}")
                        self.record_lines(lines)
                        continue
                self.develop_line(tag, lines[tag], later=active[k + 1:])
            except BudgetExceeded as error:
                lines[tag]["stopped"] = str(error)[:300]
                self.event("paired", "line stopped", why=f"{tag}: {error}")
            self.record_lines(lines)

    # ----------------------------------------------------------------- paired run: the line schedule (fora.track_lines)

    @property
    def schedule(self) -> dict:
        """State "paired" "schedule": the declared rule and its settings, fixed at the track's first use and reused by
        every later phase (fora.toml edits during a run change nothing), the baseline phase's fresh-build boundary
        ("build"), and the improve phase's primary line, order and shares."""
        rec = self.st.setdefault("paired", {}).setdefault("schedule", {})
        if not rec.get("settings"):
            rec["settings"] = track_lines.params(self.ctx.settings.paired)
            rec["rule"] = track_lines.RULE
        return rec

    def incumbent_primary_expected(self) -> bool:
        """Whether this paired track's incumbent line is expected to be primary (fora.track_lines rule point 1),
        judged from the pin as fixed at launch: an eligible control (editable, or a qualified replay control) that is
        not suspended (pin.json or the registry now) and has a starting point in the track (its recovered copy, or
        A2's migration with [paired] migrate). Its check in the improve phase decides for good."""
        pin = self.pin
        if not self.paired_mode or (self.ctx.settings.run or {}).get("paired_final") or not pin.get("sha256"):
            return False  # a track only: never the paired run's final step
        if not (pin.get("editable") or (pin.get("qualified") and self.ctx.settings.paired.get("migrate", True))):
            return False
        return not self.pin_suspended()

    def incumbent_needs_formulation(self) -> bool:
        """Whether the incumbent line needs this track's reviewed formulation (C0): A2's migration of a pin without
        editable source builds from it, and so does a recovered copy whose pinned formulation is missing."""
        if not self.pin.get("editable"):
            return True
        path = self.pin.get("formulation")
        return not (path and Path(path).is_file())

    def pinned_candidate(self) -> Candidate | None:
        """The pin's recorded editable candidate (None without one, or unreadable)."""
        try:
            return Candidate.from_dict(json.loads(Path(self.pin["candidate"]).read_text())) \
                if self.pin.get("editable") and self.pin.get("candidate") else None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def dev_cases(self) -> list[Case]:
        """A line's development cases: public, TRAIN, tiny and regression (never a validation case)."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        stored = self.st.get("cases") or {}
        return [*self.p.public, *(Case.from_dict(c) for c in stored.get(TRAIN, [])), *kit.tiny, *kit.regression]

    def blocking_check_s(self) -> float:
        """Time of one blocking regression check (the incumbent copy's, or the fresh parent's repair check)."""
        cases = [c for c in (self.kit.regression if self.kit else []) if feasibility.blocks(c)]
        return self.estimate(cases) if cases else 0.0

    def build_boundary(self, before: str) -> dict:
        """The fresh build's boundary (fora.track_lines.build_keep) from now: the improve phase's shared steps (the
        audit of A5's tests, A6's adversarial loop against both starting solvers at its declared [data.adversary]
        minutes each, the blocking checks of the pin and both parents, and A2's migration C2 when the pin has no
        editable source), the
        incumbent line's claim and the fresh line's own claim, on the development cases known now (limits: no
        reference run yet). Returns the record kept in state "paired" "schedule" "build"."""
        cfg = self.schedule["settings"]
        dev = self.dev_cases()
        refs = self.estimate(dev)
        pinned = self.pinned_candidate()
        n_inc = self.nominate_reserve(dev, cuts=a4_applicable_safe(pinned) if pinned is not None else True,
                                      decomposition=self.decomposable(pinned), hybrid=self.combinable(pinned),
                                      tag="incumbent")
        n_fresh = self.nominate_reserve(dev, cuts=True, decomposition=self.decomposable(None),
                                        hybrid=self.combinable(None), tag="fresh")
        adversary = dict(a6.ADVERSARY) | dict((self.ctx.settings.data or {}).get("adversary") or {})
        probes = 2 * 60.0 * float(adversary.get("minutes", 10))
        # Both the pinned bytes and their working copy are checked, then the fresh parent at its turn.
        checks = 3 * self.blocking_check_s()
        migration = 0.0
        if not self.pin.get("editable") and self.kit is not None:
            migration = self.estimate([*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress,
                                       *self.gate_cases()])
        shared = track_lines.AUDIT_ALLOWANCE_S + probes + checks + migration
        inc = track_lines.claim(references_s=refs, reserve_s=n_inc, search_min_s=cfg["search_min_s"])
        own = track_lines.claim(references_s=refs, reserve_s=n_fresh, search_min_s=cfg["search_min_s"])
        keep = track_lines.build_keep(shared_s=shared, incumbent_claim_s=inc, fresh_claim_s=own)
        now = time.time()
        deadline = float(self.ctx.budget.deadline)
        work = self.planned_work
        fresh = (work.get("lines") or {}).get("fresh") or {}
        return {"plan": {"level": work.get("level"), "fresh_reserved": fresh.get("reserved"), "why": fresh.get("why")},
                "before": before, "time": round(now, 3), "boundary": round(deadline - keep, 3), "keep_s": round(keep, 1),
                "left_s": round(deadline - now, 1), "build_s": round(deadline - keep - now, 1),
                "parts": {"shared_s": round(shared, 1), "audit_s": track_lines.AUDIT_ALLOWANCE_S,
                          "probes_s": round(probes, 1), "checks_s": round(checks, 1), "migration_s": round(migration, 1),
                          "incumbent_claim_s": round(inc, 1), "fresh_claim_s": round(own, 1), "references_s": round(refs, 1),
                          "search_min_s": cfg["search_min_s"], "incumbent_reserve_s": round(n_inc, 1),
                          "fresh_reserve_s": round(n_fresh, 1)},
                "stopped": False}

    def fresh_build_boundary(self, before: str) -> None:
        """fora.track_lines rule point 2, baseline phase: while the incumbent line is expected primary, the fresh line's
        A1/A2 build and its C0-C2 checks stop at the boundary (build_boundary). Called before C0 (`before` "C0") and
        before the build loop ("A2"); C0 is bounded too unless the incumbent line needs the track's reviewed
        formulation (incumbent_needs_formulation: then C0 belongs to its setup and the boundary starts at the build).
        The kit, the suites and A6's TRAIN (step 1) are never bounded: both lines need them. The deadline drops to the
        boundary for the rest of the phase; a boundary already passed stops the build at once (BudgetExceeded): the
        fresh line ends without a parent, a baseline frozen before it is handed off."""
        if not self.paired_mode:
            return
        rec = self.schedule  # the rule's settings are fixed at the track's first phase
        if self.full is None or self.ctx.budget.deadline is None or not self.incumbent_primary_expected():
            return
        build = rec.get("build")
        if build is not None and build.get("lifted"):  # the fresh line became primary (resume_fresh_build)
            return
        if build is None:
            if before == "C0" and self.incumbent_needs_formulation():
                return
            build = rec["build"] = self.build_boundary(before)
            self.event("schedule", "fresh build bounded", why=(
                f"the incumbent line is expected primary: the fresh line's {'C0-C2' if before == 'C0' else 'A2 build and C1-C2'} "
                f"stop {build['keep_s']:.0f} s before the deadline ({build['build_s']:.0f} s from now): shared steps "
                f"{build['parts']['shared_s']:.0f} s + incumbent claim {build['parts']['incumbent_claim_s']:.0f} s + "
                f"fresh claim {build['parts']['fresh_claim_s']:.0f} s (each with its protected "
                f"{build['parts']['search_min_s']:.0f} s search window)"
                + (f"; the budget plan did not reserve the fresh line (work level {build['plan']['level']})"
                   if build["plan"].get("fresh_reserved") is False else "")))
        boundary = float(build["boundary"])
        if boundary < self.ctx.budget.deadline:
            self.ctx.budget.deadline = boundary
        if time.time() >= boundary:
            raise BudgetExceeded(f"the fresh line's build stops at its boundary ({build['keep_s']:.0f} s before the "
                                 "deadline are the incumbent line's and its own claims)")

    def resume_fresh_build(self, fresh: dict) -> None:
        """The incumbent copy proved unusable (no parent after its recovery and check) after the fresh build stopped at
        its boundary: the fresh line is now primary (fora.track_lines rule point 1), so its build resumes here, as in
        the baseline phase (C0 if it never ran, then the method loop through C2), bounded by the deadline only. The
        method the boundary interrupted is tried again. A baseline verified now becomes the fresh parent."""
        build = self.schedule.get("build")
        if not build or not build.get("stopped") or build.get("lifted") or self.st.get("baseline"):
            return
        build["lifted"] = _now()
        methods = self.st.setdefault("methods", {"tried": [], "current": None})
        tried = methods.setdefault("tried", [])
        if methods.get("current") and tried and tried[-1] == methods["current"]:
            tried.pop()  # interrupted at the boundary, never judged: it gets its turn again
        self.event("schedule", "fresh build resumed", why=f"no usable incumbent parent: the fresh line is primary; its "
                   f"build resumes with {self.ctx.budget.remaining_s():.0f} s left (bounded by the deadline only)")
        self._baseline_body()  # BudgetExceeded: the track's own deadline, the improve phase stops as before
        base = self.st.get("baseline")
        if base:
            fresh.update(parent=self.candidate(base), review_record=base.get("review_record"),
                         why=f"this track's A1/A2 baseline, built through C0-C2 without seeing the incumbent (resumed in "
                             f"the improve phase after the incumbent copy proved unusable)")
        else:
            fresh["why"] = f"{fresh['why']}; the resumed build produced no verified baseline"

    def boundary_stop(self, error: Exception) -> str | None:
        """Why the baseline phase ended without a baseline, when the fresh build stopped at its boundary (recorded in
        the schedule); None for any other stop (a model-call cap, or a stop before the boundary was set). Once set,
        the boundary is the phase's deadline, so every time stop after it is the boundary's: the clock reaching it, or
        need() refusing a stage (C1, C2) that would cross it."""
        build = self.st.get("paired", {}).get("schedule", {}).get("build")
        if not build or build.get("lifted") or "model calls used" in str(error):
            return None
        build["stopped"] = True
        build["stopped_at"] = round(time.time(), 3)
        planned = build.get("plan") or {}
        return (f"the fresh line ends without a parent: its build stopped at the boundary that keeps the incumbent "
                f"line's claim and its own ({build['keep_s']:.0f} s before the deadline; fora.track_lines): {error}"
                + (f"; the budget plan did not reserve it (work level {planned.get('level')}; budget.json work)"
                   if planned.get("fresh_reserved") is False else ""))

    def declare_lines(self, lines: dict, active: list[str]) -> None:
        """The improve phase's schedule record: the primary line (with why), the order of work, the shares; a line
        that has no parent gets a budget record saying why it ended."""
        rec = self.schedule
        cfg = rec["settings"]
        lead = track_lines.primary(active)
        inc = lines.get("incumbent") or {}
        rec.update({"primary": lead, "order": list(active),
                    "shares": track_lines.shares(active, cfg["fresh_share"]),
                    "why": ("the incumbent copy is usable (recovered or migrated, passes its blocking regression check): "
                            "the incumbent line is primary" if lead == "incumbent" else
                            f"no usable incumbent parent ({(inc.get('why') or 'none')[-200:]}): the fresh line is primary"
                            if lead == "fresh" else "no line has a usable parent"),
                    "decided": _now()})
        for tag, line in lines.items():
            if line.get("parent") is None:
                line["budget"] = self.ended_budget(tag, line, active)

    def ended_budget(self, tag: str, line: dict, active: list[str]) -> dict:
        """The budget record of a line that ended without a parent: no window, the reason, the build boundary."""
        cfg = self.schedule["settings"]
        why = line.get("why") or ""
        out = {"role": None, "search_min_s": cfg["search_min_s"], "window_s": None, "protected_s": 0.0,
               "ended": why if len(why) <= 400 else "... " + why[-400:], "rule": track_lines.VERSION}
        build = self.schedule.get("build")
        if tag == "fresh" and build:
            out["build_boundary"] = {k: build.get(k) for k in ("before", "keep_s", "build_s", "stopped", "plan")}
        if tag in active:  # a secondary line that lost its parent at its turn
            out["role"] = track_lines.role(tag, active)
        return out

    def fresh_claim(self, fresh: dict, *, protected: float | None = None, after_check: bool = False) -> float:
        """The fresh line's claim at its turn (fora.track_lines.claim): its references, its blocking check, its
        protected window (`protected`: the window actually granted, default [paired] search_min_minutes) and its
        nomination reserve. `after_check`: only the work that follows its blocking check (the check spends its own
        allocation)."""
        dev = self.dev_cases()
        parent = fresh.get("parent")
        search = self.schedule["settings"]["search_min_s"] if protected is None else max(0.0, float(protected))
        return track_lines.claim(references_s=self.estimate(dev), check_s=0.0 if after_check else self.blocking_check_s(),
                                 reserve_s=self.nominate_reserve(dev, cuts=a4_applicable_safe(parent) if parent else True,
                                                                 decomposition=self.decomposable(parent),
                                                                 hybrid=self.combinable(parent), tag="fresh"),
                                 search_min_s=search)

    def granted_protection(self, tag: str, lines: dict) -> float | None:
        """The protected search window an earlier line actually held for `tag` at its turn (fora.track_lines.window
        "later": a reduced one included, 0 when nothing could be held); None when no earlier line recorded a hold."""
        for other in self.LINES:
            if other == tag:
                break
            for hold in (((lines.get(other) or {}).get("budget") or {}).get("held_for_later") or []):
                if hold.get("tag") == tag:
                    return round(float(hold.get("protected_s") or 0.0), 1)
        return None

    def secondary_fresh_turn(self, fresh: dict, lines: dict) -> None:
        """The secondary fresh line's turn (fora.track_lines rule point 2): its blocking check and failure-driven
        repair stop where the work that FOLLOWS the check begins: its references, the protected window the earlier
        line actually granted it (a reduced one passed through; the configured one when none was recorded) and its
        nomination reserve. The check spends its own allocation (a claim of exactly the time left fits). Recorded in
        the line as "turn"."""
        granted = self.granted_protection("fresh", lines)
        keep = self.fresh_claim(fresh, protected=granted, after_check=True)
        fresh["turn"] = {"left_s": round(self.ctx.budget.remaining_s(), 1), "claim_s": round(self.fresh_claim(
            fresh, protected=granted), 1), "keep_s": round(keep, 1), "granted_protected_s": granted,
            "check_s": round(self.blocking_check_s(), 1)}
        self.repair_fresh(fresh, keep=keep)

    def repair_fresh(self, fresh: dict, *, keep: float | None = None) -> None:
        """The fresh parent's failure-driven repair (repair_failures). `keep`: seconds before the deadline where it
        stops (a secondary line: its own claim, fora.track_lines rule point 2): a repaired or unharmed parent is
        handed off; a repair unresolved, or a check that does not fit before the boundary, ends the line without a
        parent. Without `keep` (a primary line) the deadline alone bounds it, as before."""
        before = fresh.get("parent")
        if before is None:
            return
        saved = self.ctx.budget.deadline
        if keep is not None and saved is not None:
            self.ctx.budget.deadline = saved - keep
            self.event("schedule", "fresh repair bounded", why=f"the secondary fresh line's blocking check and repair "
                       f"stop {keep:.0f} s before the deadline (its own claim)")
        try:
            repaired = self.repair_failures(before)
        except BudgetExceeded as error:
            if keep is None:
                raise
            fresh.update(parent=None, why=f"{fresh['why']}; its blocking check does not fit before its boundary: {error}")
            return
        finally:
            self.ctx.budget.deadline = saved
        if repaired.id != before.id:
            fresh.update(parent=repaired, review_record=(self.st.get("baseline") or {}).get("review_record"),
                         why=f"{fresh['why']}; repaired after blocking failures: {before.id} -> {repaired.id}")
        elif any(r.get("incumbent") == before.id and r.get("outcome") == "unresolved" for r in self.st.get("repairs") or []):
            fresh.update(parent=None, why=f"{fresh['why']}; fails blocking regression cases and the repair is unresolved"
                         + (" before its boundary" if keep is not None else ""))

    def line_window(self, tag: str, dev: list[Case], reserve: float, later: list[str]) -> dict:
        """fora.track_lines rule point 3 at a line's turn (after its references): its window, protected part, what it
        holds for the later lines (their claims with the measured reference times, and their protected windows) and
        its share; logged as "schedule: line window"."""
        cfg = self.schedule["settings"]
        active = list(self.st.get("paired", {}).get("active") or [tag])
        weights = track_lines.shares(active, cfg["fresh_share"])
        base = {"role": track_lines.role(tag, active), "share": weights.get(tag, 1.0), "search_min_s": cfg["search_min_s"],
                "reserve_s": round(reserve, 1), "rule": track_lines.VERSION}
        left = self.ctx.budget.remaining_s()
        if left == float("inf"):
            return base | {"window_s": None, "protected_s": None, "later": []}
        claims = []
        for m in later:
            parent = (self.lines.get(m) or {}).get("parent")
            claims.append({"tag": m, "share": weights.get(m, 0.0), "claim_s": self.estimate(dev) + self.nominate_reserve(
                dev, cuts=a4_applicable_safe(parent) if parent is not None else True,
                decomposition=self.decomposable(parent), hybrid=self.combinable(parent), tag=m)
                + (self.blocking_check_s() if m == "fresh" and track_lines.role(m, active) == track_lines.SECONDARY else 0.0)})
        plan = base | track_lines.window(left, reserve=reserve, search_min_s=cfg["search_min_s"],
                                         share=weights.get(tag, 1.0), later=claims) | {"left_s": round(left, 1)}
        self.event("schedule", "line window", why=track_lines.describe(tag, plan))
        return plan

    def record_lines(self, lines: dict) -> None:
        """The lines in state "paired" (candidates by entry, never by object)."""
        out = {}
        for tag, line in lines.items():
            row = {k: v for k, v in line.items() if k not in ("parent", "formulation")}
            parent = line.get("parent")
            if parent is not None:
                row["parent"] = self.entry(parent, sha256=self.sha_of(parent))
            if line.get("formulation") is not None:
                row["formulation"] = f"pinned formulation v{line['formulation'].version}"
            out[tag] = row
        with self.lock:
            self.st.setdefault("paired", {})["lines"] = out
        self.save()

    def pinned_source(self) -> str | None:
        """The pinned incumbent's exact bytes, checked against the pin (None when absent or changed)."""
        path = self.pin.get("path")
        if not self.pin.get("sha256") or not path or not Path(path).is_file():
            return None
        data = Path(path).read_bytes()
        return data.decode() if releases.sha256(data) == self.pin["sha256"] else None

    def pin_suspended(self) -> bool:
        """Whether the pinned incumbent is suspended: at its qualification (pin.json) or in the registry now."""
        if self.pin.get("suspended"):
            return True
        try:
            return self.pin.get("sha256") in registry.view(self.ctx.settings, self.key)["suspended"]
        except Exception:  # noqa: BLE001 - an unreadable registry: the pin as recorded
            return False

    def paired_parents(self) -> dict:
        """The track's two starting points: {"incumbent": {...}, "fresh": {...}}, each with "parent" (a Candidate or
        None) and "why". The incumbent copy is the pin's editable source when its assembly reproduces the pinned bytes
        (the original is never modified); a legacy release without editable source is a replay control only, unless
        A2 migrates it into a NEW candidate (C2 like a baseline). With no eligible incumbent the track develops its
        fresh solver only (the first run)."""
        lines = {tag: {"tag": tag, "parent": None, "why": ""} for tag in self.LINES}
        base = self.st.get("baseline")
        fresh = lines["fresh"]
        if base:
            fresh.update(parent=self.candidate(base), review_record=base.get("review_record"),
                         why="this track's A1/A2 baseline, built through C0-C2 without seeing the incumbent")
        else:
            fresh["why"] = "no verified fresh baseline in this track: " + ("; ".join(self.st.get("unresolved") or []) or "none")
        inc = lines["incumbent"]
        pin = self.pin
        if not pin.get("sha256"):
            inc["why"] = pin.get("why") or "no eligible incumbent in the registry: fresh development only (a first run)"
            return lines
        if self.pin_suspended():  # issue 13: the starting points the budget planned (fora.paired.starting_points)
            inc["why"] = (f"the pinned incumbent {pin['sha256'][:12]} is suspended (a confirmed failure): its copy is "
                          "not developed and it is no control; fresh development only")
            return lines
        pinned = self.pinned_source()
        if pinned is None:
            inc["why"] = "the pinned copy is missing or its bytes no longer match the pinned SHA-256"
            return lines
        if pin.get("editable"):
            try:
                cand = Candidate.from_dict(json.loads(Path(pin["candidate"]).read_text()))
                text = engine.compose(cand.solver, cand.strengthening, loader=pin.get("loader") or "current")
            except (OSError, ValueError, KeyError, TypeError) as error:
                inc["why"] = f"the pinned editable source is unreadable ({type(error).__name__}): replay control only"
                return lines
            if releases.sha256(text) != pin["sha256"]:
                inc["why"] = "the recovered source does not reproduce the pinned bytes: replay control only"
                return lines
            formulation = None
            if pin.get("formulation") and Path(pin["formulation"]).is_file():
                try:
                    formulation = Formulation.from_dict(json.loads(Path(pin["formulation"]).read_text()))
                except (OSError, ValueError, TypeError):
                    formulation = None
            inc.update(parent=cand, formulation=formulation, loader=pin.get("loader"),
                       why=f"the pinned incumbent {pin['sha256'][:12]}: its recorded candidate"
                           + (" with its A4 module" if cand.strengthening else "")
                           + f" reproduces the pinned bytes with the {pin.get('loader')} loader"
                           + ("; its reviewed formulation is recovered" if formulation is not None else ""))
            return lines
        mode = self.ctx.settings.paired.get("migrate", True)
        if not mode or self.reviewed is None or self.kit is None:
            inc["why"] = ("no editable source: the pinned bytes serve as the replay control only"
                          + ("" if mode else " (migration off)"))
            return lines
        cand, record, why = self.migrate_incumbent(pinned, pin["sha256"])
        if cand is None:
            inc["why"] = f"no editable source; A2's migration did not pass C2 ({why}): replay control only"
        else:
            inc.update(parent=cand, review_record=record, migrated=True,
                       why=f"no editable source: A2 migrated the pinned bytes into {cand.id}, which passed C2")
        return lines

    def migrate_incumbent(self, legacy: str, sha: str) -> tuple[Candidate | None, str | None, str]:
        """A2's migration of a legacy release into a NEW candidate, then C2 (A5's baseline review on public, tiny,
        regression, stress and gate cases). Returns (candidate, its C2 record, why)."""
        try:
            cand = a2.migrate(self.p, self.reviewed, legacy, sha, self.ctx, gate=self.gate_cases())
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001
            self.event("A2", "migration failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return None, None, f"{type(error).__name__}: {str(error)[:200]}"
        self.store(cand)
        self.event("A2", "migrated", why=f"legacy {sha[:12]} -> {cand.id}")
        gate = self.gate_cases()
        cases = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress, *gate]
        self.need("C2 (migration)", self.estimate(cases))
        report = self.evaluate(cand, cases, f"C2-{self.st['counters'].get('C2', 0) + 1}")
        review = self.review("C2", a5.review_baseline, self.p, self.kit, self.reviewed, cand, report, self.ctx,
                             cases=gate, subject=cand.id, author="A2", artifact=cand)
        review = self.enforce_blocking(review, report)
        disclosed = [n for n in (review.evidence.get("disclosed") or []) if isinstance(n, str)]
        if disclosed:
            self.disclose(disclosed)
        if review.decision != PASS:
            return None, None, f"C2 {review.decision}"
        return cand, self.last_record, "C2 PASS"

    def probe_parents(self, lines: dict) -> list[Case]:
        """A6 probes both starting solvers on training cases (amendment section 2): its TRAIN set (made in the
        baseline phase for A2's gate) is reused; the adversarial loop runs against each parent's composed source in
        turn, and against the pinned bytes when they are a replay control only (never shown to A6). Kept defeats
        and twins are TRAIN; feasibility defeats become blocking regression cases (block_defeats). Returns TRAIN."""
        sources = [(tag, engine.compose(line["parent"].solver, line["parent"].strengthening))
                   for tag, line in lines.items() if line.get("parent") is not None]
        pinned = self.pinned_source()
        if pinned is not None and lines["incumbent"].get("parent") is None:
            sources.append(("control", pinned))
        stored = self.st.get("cases") or {}
        existing = {"train": [Case.from_dict(c) for c in stored.get(TRAIN, [])]} if stored.get(TRAIN) else None
        train = list(existing["train"]) if existing else []
        merged: dict = {"train": [], "twins": [], "validation": [], "rows": [], "minutes": 0.0, "calls": 0, "per_parent": {}}
        if not sources:
            return self.record_datasets(train, merged)
        try:
            first_tag, first = sources[0]
            built = a6.build(self.p, self.ctx, out_dir=self.ctx.run_dir / "cases", seed=self._a6_seed(), incumbent=first,
                             **({"existing": existing} if existing else {}))
            results = {first_tag: built["adversarial"]}
            for k, (tag, source) in enumerate(sources[1:], 1):
                results[tag] = a6.challenge(self.p, self.ctx, built["spec"], built["generator"], source,
                                            out_dir=self.ctx.run_dir / "cases" / f"adversarial-{tag}",
                                            seed=self._a6_seed() + 7919 * k)
        except BudgetExceeded as error:
            if self.out_of_time():
                raise
            self.event("cases", "A6 skipped", why=str(error))
            return self.record_datasets(train, merged)
        except Exception as error:  # noqa: BLE001
            self.event("cases", "A6 failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return self.record_datasets(train, merged)
        for tag, adversarial in results.items():
            merged["train"] += list(adversarial.get("train") or [])
            merged["twins"] += self._twins(adversarial)
            merged["rows"] += list(adversarial.get("rows") or [])
            merged["minutes"] = round(merged["minutes"] + float(adversarial.get("minutes") or 0.0), 2)
            merged["calls"] += int(adversarial.get("calls") or 0)
            merged["per_parent"][tag] = {"probes": len(adversarial.get("rows") or []),
                                         "defeats": [c.name for c in adversarial.get("train") or []]}
        train = self.a6_cases(built | {"adversarial": merged})
        self.event("A6", "probed both starting solvers", why="; ".join(
            f"{tag}: {len(v['defeats'])} defeat(s) of {v['probes']} probe(s)" for tag, v in merged["per_parent"].items()))
        kept = self.record_datasets(train, merged)
        self.st.setdefault("datasets", {}).setdefault("adversarial", {})["per_parent"] = merged["per_parent"]
        self.save()
        return kept

    def check_incumbent_line(self, line: dict) -> None:
        """The pinned bytes and the incumbent copy on every known-feasible blocking regression case: a confirmed
        feasibility failure of the pinned bytes suspends them (the no-incumbent rule then applies in the common
        comparison); a failing copy is not evolved."""
        if not self.pin.get("sha256") or self.kit is None:
            return
        cases = [c for c in self.kit.regression if feasibility.blocks(c)]
        pinned = self.pinned_source()
        if not cases or pinned is None:
            return
        self.need("incumbent check", self.estimate(cases))
        report = engine.evaluate(pinned, cases, slug=self.p.slug, python=self.ctx.python, checker=self.checker,
                                 workers=self.ctx.workers, keep=self.ctx.run_dir / "pinned" / "check")
        failing = self.blocking_failures(report)
        line["control_check"] = {"cases": len(cases), "failing": failing}
        if failing:
            self.suspend_hash(self.pin["sha256"], f"confirmed feasibility failure of the pinned incumbent on blocking "
                              f"regression cases {failing}", witnesses=[c for c in cases if c.name in failing],
                              candidate=self.pin.get("candidate_id"))
            line["control_suspended"] = True
        parent = line.get("parent")
        if parent is not None:
            fails = self.blocking_failures(self.evaluate(parent, cases, "incumbent-line-check"))
            if fails:
                line.update(parent=None, why=f"{line['why']}; the incumbent copy fails blocking regression cases "
                                             f"{fails}: not evolved")

    @property
    def planned_work(self) -> dict:
        """A paired track's planned work (budget.json "work" beside pin.json; fora.track_lines.WORK_RULE): its level,
        the reserved lines and the nomination variant cap the plan fixed before dispatch. {} outside a track or when
        the budget declares none (a budget prepared before the rule)."""
        if self._work is None:
            self._work = {}
            run_cfg = self.ctx.settings.run or {}
            if run_cfg.get("paired") and not run_cfg.get("paired_final"):
                try:
                    data = json.loads((Path(run_cfg["paired"]).parent / "budget.json").read_text())
                    self._work = dict(data.get("work") or {}) if isinstance(data, dict) else {}
                except (OSError, ValueError, TypeError):
                    self._work = {}
        return self._work

    def nominate_reserve(self, cases: list[Case], *, cuts: bool = True, decomposition: bool = False,
                         hybrid: bool = False, tag: str | None = None) -> float:
        """Time a line's development comparison needs: B, `finalists` A3 candidates and, when A4 applies to the parent
        (`cuts`; otherwise C and HC are never run), C and HC on the development cases (with the sealed C2 set), and R
        when A4's decomposition path applies (`decomposition`, plan task 12), HR when the hybrid applies (`hybrid`, plan
        task 13), then the nominee reviews ([paired] nominate_minutes / 2), and line `tag`'s five-variant ablation when
        the launch plan reserved it (ablation_reserve). A paired plan that reduced the variants (budget.json work
        "variants_cap") reserves only that many: the others run only on time left (need() skips them otherwise)."""
        sealed = list(self.kit.stress) if self.policy.sealed and self.kit else []
        variants = 1 + self.policy.finalists + (2 if cuts else 0) + (1 if decomposition else 0) + (1 if hybrid else 0)
        cap = self.planned_work.get("variants_cap")
        if isinstance(cap, int) and cap > 0:
            variants = min(variants, cap)
        return variants * self.nomination_stage_s([*cases, *sealed]) + 60.0 * float(
            self.ctx.settings.paired.get("nominate_minutes", 8)) / 2 + self.ablation_reserve(cases, tag)

    def nomination_stage_s(self, cases: list[Case]) -> float:
        """Before reference runs, price the actual cases with the same observation and formula as work_plan.
        Replacing a fast observed parent with full limits here can cancel a fully reserved fresh build at C0."""
        seen = (self.planned_work.get("per_case") or {}).get("seen_s")
        if self.measured or seen is None:
            return self.expect(cases)
        return track_lines.stage_s([c.time_limit for c in cases], workers=self.ctx.workers, seen=seen)

    def ablation_plan(self, tag: str | None) -> dict:
        """Plan task 13: line `tag`'s five-variant development ablation as the launch plan fixed it (budget.json work
        lines.<tag>.ablation: reserved or not, rounds, variants); {} with [strategy] hybrid off or no such line."""
        if not (self.strategy_on and self.strategy.get("hybrid")) or tag is None:
            return {}
        row = ((self.planned_work.get("lines") or {}).get(tag) or {}).get("ablation")
        return dict(row) if isinstance(row, dict) else {}

    def ablation_reserve(self, cases: list[Case], tag: str | None) -> float:
        """The ablation's time in the nomination reserve: rounds x variants x one development stage, only when the launch
        plan reserved it for `tag` (otherwise it runs only on time left beyond the nominee reviews: never stolen)."""
        plan = self.ablation_plan(tag)
        if not plan.get("reserved"):
            return 0.0
        variants = int(plan.get("variants") or (len(ablations.FIVE) + 1))  # include HR's pricing-off control
        return int(plan.get("rounds") or 1) * variants * self.nomination_stage_s(cases)

    def develop_line(self, tag: str, line: dict, *, later=()) -> None:
        """One starting point: its references on development cases, A3/A4 from the parent (its own folders,
        populations and seeds), A4's admission, and the development comparison that nominates at most one reviewed
        candidate. The line schedule (fora.track_lines, rule point 3): after the references the line's window is
        fixed (line_window: its nomination reserve, its protected search window, the claims held for the `later`
        lines, then its share of the rest); its A3/A4 iterations are its share of the track's, its A3/A4 calls its
        share of what is left (the last line gets every call left); unused time and calls pass to the next line."""
        p, kit, ctx = self.p, self.kit, self.ctx
        parent = line["parent"]
        formulation = line.get("formulation") or self.reviewed
        if formulation is None:
            line["why"] = f"{line['why']}; no reviewed formulation to evolve from"
            return
        saved, self.reviewed = self.reviewed, formulation
        line["default"] = self.default_nominee(tag, line, parent)  # stands if the line runs out of time
        if line["default"]:
            line["nominee"] = line["default"]
        try:
            stored = self.st.get("cases") or {}
            train = [Case.from_dict(c) for c in stored.get(TRAIN, [])]
            dev = [*p.public, *train, *kit.tiny, *kit.regression]
            self.need(f"references ({tag})", self.estimate(dev))
            report = self.evaluate(parent, dev, f"reference-{tag}")
            refs = report.objectives()
            self.measured = {r.case: r.seconds for r in report.results if r.ok}
            known = {r.case: [r.solution] for r in report.results if r.ok and r.solution}
            self.record_lines(self.lines)
            search = [*p.public, *train]
            names = {c.name for c in search}
            planned = {}
            if self.strategy_on:  # plan task 10: the line's formulation first, then the track's reviewed one
                planned["strategy"] = self.strategy_selection(
                    parent, [formulation, saved], tag=tag, labels=["the line's formulation", "the track's reviewed formulation"])
                line["strategy"] = {k: planned["strategy"].get(k) for k in (
                    "variant", "selected", "plan_sha256", "method", "source", "parent", "why")}
            reserve = self.nominate_reserve(dev, cuts=a4_applicable_safe(parent), decomposition=bool(
                planned and a4.decomposition_applicable(parent, planned["strategy"])), hybrid=bool(
                planned and self.strategy.get("hybrid") and hybrids.applies(planned["strategy"])), tag=tag)
            plan = self.line_window(tag, dev, reserve, list(later))
            window = plan.get("window_s")
            b, budget = self.b, ctx.budget
            cfg = self.schedule["settings"]
            active = list(self.st["paired"].get("active") or [tag])
            weights = track_lines.shares(active, cfg["fresh_share"])
            iterations = tuple(track_lines.split_count(n, tag, active, cfg["fresh_share"]) for n in (
                int(b.get("evolution_iterations", 16)), int(b.get("research_iterations", 10))))
            caps = {r: budget.calls.get(r) for r in ("a3", "a4")}
            used = {r: budget.used.get(r, 0) for r in caps}
            share = {r: track_lines.portion_now(cap - used[r], tag, [tag, *later], weights) if cap is not None else None
                     for r, cap in caps.items()}
            for r, value in share.items():
                if value is not None:
                    budget.calls[r] = used[r] + max(0, value)
            self.search_record = {"ran": False, "why": "the search did not start", "started": _now()}
            self.proposals = []
            try:
                evolved, modules = self.searches(parent, search, {k: v for k, v in refs.items() if k in names},
                                                 {k: v for k, v in known.items() if k in {c.name for c in dev}}, dev,
                                                 tag=tag, reserve=reserve, window=window, iterations=iterations,
                                                 note=self.window_note(plan), floor=track_lines.floor_of(cfg["search_min_s"]),
                                                 **planned)
            finally:
                moved = {r: budget.calls.get(r, 0) - (used[r] + max(0, share[r])) for r in caps if share[r] is not None}
                for r, cap in caps.items():
                    if cap is not None:
                        budget.calls[r] = cap + moved.get(r, 0)
                calls = {r: budget.used.get(r, 0) - used[r] for r in caps}
                done = dict(self.search_record)
                line["budget"] = {k: v for k, v in plan.items() if k != "later"} | {
                    "window_s": None if window is None else round(max(0.0, window), 1), "reserve_s": round(reserve, 1),
                    "held_for_later": [{k: h.get(k) for k in ("tag", "claim_s", "held_s", "protected_s", "short_s",
                                                               "guaranteed", "why")} for h in plan.get("later") or []],
                    "iterations": {"a3": iterations[0], "a4": iterations[1]},
                    "calls_share": share, "calls_used": calls,
                    "reassigned": {r: v for r, v in moved.items() if v},
                    # what A3/A4 actually did (implementation plan task 1: verified from the worker calls, the
                    # iterations A3 was given and the elapsed time, never from the plan)
                    "search": {"ran": bool(done.get("ran")), "why": done.get("why"), "window_s": done.get("window_s"),
                               **{k: done[k] for k in ("attempted", "failures", "a3_mode", "a4_paths", "proposals",
                                                       "completed_iterations") if k in done},
                               "iterations": done.get("iterations"), "candidates": done.get("candidates"),
                               "calls": {r: calls.get(r, 0) for r in ("a3", "a4")}, "started": done.get("started"),
                               "ended": done.get("ended") or _now(),
                               "elapsed_s": round(float(done.get("ended") or _now()) - float(done["started"]), 1),
                               "rounds": [{k: d.get(k) for k in ("round", "action", "folder", "facts")}
                                          for d in self.st.get("search_decisions") or []
                                          if d.get("line") == tag and float(d.get("time") or 0) >= float(done["started"])]}}
            # Admission and nomination never consume a later line's hold (fora.track_lines rule point 2): they stop
            # where the claims this line held for the later lines begin; the last line is bounded by the deadline.
            held = round(sum(float(h.get("held_s") or 0.0) for h in plan.get("later") or []), 1)
            ends = budget.deadline
            line["budget"]["bounded"] = {"held_s": held, "why": (
                f"A4 admission and nomination stop {held:.0f} s before the deadline: the later lines' held claims"
                if held > 0 else "the last line: A4 admission and nomination are bounded by the deadline alone")}
            if ends is not None and held > 0:
                budget.deadline = ends - held
            try:
                module = self.admit(parent, modules, known, folder=f"research/{tag}") if modules else None
                found = {}
                if self.proposals:  # plan task 12: A4's decomposition path (C4, then A2's integration)
                    found["decomposition"] = self.admit_decomposition(parent, self.proposals, folder=f"research/{tag}")
                    line["decomposition"] = {k: v for k, v in found["decomposition"].items() if k != "candidate"}
                nominee = self.nominate(tag, line, parent, evolved, module, refs, dev, **found)
            finally:
                budget.deadline = ends
            line["nominee"] = nominee if nominee is not None else line.get("default")
        finally:
            if self.reviewed is formulation:  # else C0 corrected it meanwhile (a combined run)
                self.reviewed = saved

    @staticmethod
    def window_note(plan: dict) -> str:
        """Why a line's window is what it is, for the "search: skipped" event (the protection made visible)."""
        if plan.get("window_s") is None:
            return ""
        if plan.get("short_s"):
            return (f"{plan['role']} line: only {plan['protected_s']:.0f} s of its protected {plan['search_min_s']:.0f} s "
                    f"fit ({plan['left_s']:.0f} s left, {plan['reserve_s']:.0f} s nomination reserve): the track's time "
                    "is spent")
        return f"{plan['role']} line: protected {plan['protected_s']:.0f} s of {plan['search_min_s']:.0f} s"

    def default_nominee(self, tag: str, line: dict, parent: Candidate) -> dict | None:
        """The unchanged parent, when it already carries an independent review in this run (the fresh baseline's C2;
        a migrated copy's C2). The incumbent copy that reproduces the pinned bytes IS the control: no nominee."""
        sha = self.sha_of(parent)
        if sha == self.pin.get("sha256"):
            return None
        record = line.get("review_record")
        if not record:
            return None
        return self.nominee_entry(tag, "B", parent, record, development=None,
                                  why="the unchanged starting point (no development improvement nominated)")

    def nominee_entry(self, tag: str, variant: str, cand: Candidate, record: str, *, development: dict | None,
                      why: str, module: str | None = None, decomposition: str | None = None) -> dict:
        binding = self.ctx.run_dir / record
        binding = binding.with_name(binding.stem + ".binding.json")
        try:
            bound = json.loads(binding.read_text())
        except (OSError, ValueError):
            bound = {}
        return self.entry(cand, line=tag, variant=variant, sha256=self.sha_of(cand), review_record=record,
                          review={k: bound.get(k) for k in ("checkpoint", "decision", "reviewer_models_used",
                                                            "author_models_used", "same_model", "same_family",
                                                            "independent", "not_independent", "artifact_sha256")},
                          development=development, module=module, why=why, track=self.track,
                          experiment=(self.pin.get("experiment") or {}).get("id"),
                          **({"decomposition": decomposition} if decomposition else {}))

    def dev_score(self, report: Report, refs: dict, names: set[str]) -> float:
        """Mean official score on the parent's development cases (public and TRAIN) against the parent's own
        objectives: a development screen only (weight 0 in any promotion)."""
        rows = [r for r in report.results if r.case in names and selection.measured(r)]
        if not rows:
            return 0.0
        return round(sum(selection.case_score(r, refs.get(r.case), self.p.direction) for r in rows) / len(rows), 6)

    def nominate(self, tag: str, line: dict, parent: Candidate, evolved: list[Candidate], module, refs: dict,
                 dev: list[Case], *, decomposition: dict | None = None) -> dict | None:
        """B/H/C/HC of one parent on DEVELOPMENT cases (public, TRAIN, tiny, regression; the sealed C2 set as a gate),
        never a validation case. Gates first (fora.selection.gates); then the development score against the parent's
        objectives; a variant must beat B by more than min_gain. The best (then the next) gets A5's C3/C4 review; the
        first PASS is the line's nominee. Every skipped, blocked, rejected or unchosen variant keeps its reason. Plan task
        12: `decomposition` (admit_decomposition) adds R, the parent with A4's approved decomposition integrated by A2;
        its changed solver gets C3 (the mathematics passed C4 at admission) bound to the proposal's digest. Plan task 13
        (enabled runs with [strategy] hybrid): for a hybrid line, HR (hybrid_variant: A2 combines the tested unpriced
        ALNS with R's approved prices) only after the ALNS body passed every development gate here and R was measured;
        then the five-variant ablation (development_ablation) on the same development cases with the seed schedule,
        whose combination verdict an HR must win to be nominated (ablation_blockers); the nominee is frozen with the
        ablation's digest (freeze_ablation) before the track closes."""
        policy, direction, kit = self.policy, self.p.direction, self.kit
        variants: list[tuple[str, Candidate | None, str | None]] = [("B", parent, None)]
        hs = list(evolved)[:policy.finalists]
        variants.append(("H", hs[0] if hs else None, None if hs else "A3 found no candidate better than the parent on training"))
        variants += [(f"H{k + 2}", cand, None) for k, cand in enumerate(hs[1:])]
        dropped = [c.id for c in list(evolved)[policy.finalists:]]
        if module is None:
            why = "no admitted A4 module" if a4_applicable_safe(parent) else "A4 not applicable to the parent"
            variants += [("C", None, why), ("HC", None, why)]
        else:
            c, why = self.integrate(parent, module)
            variants.append(("C", c, None if c else f"incompatible: {why}"))
            if not hs:
                variants.append(("HC", None, "no A3 candidate to combine"))
            else:
                hc, why = self.integrate(hs[0], module)
                variants.append(("HC", hc, None if hc else f"incompatible: {why}"))
        if decomposition is not None:
            variants.append(("R", decomposition.get("candidate"), None if decomposition.get("candidate")
                             else decomposition.get("why")))
        sealed_cases = list(kit.stress) if policy.sealed and kit else []
        sealed = {c.name for c in sealed_cases}
        full = [*dev, *sealed_cases]
        known_feasible = set(refs) | {c.name for c in dev if c.kind == REGRESSION and (c.expected or {}).get("feasible") is not False} \
            | {c.name for c in full if c.kind in (TINY, STRESS) and (c.expected or {}).get("feasible") is True}
        names = {c.name for c in dev if c.kind in (PUBLIC, TRAIN)}
        allowed = ({parent.strengthening.strip()} if parent.strengthening else set()) | (
            {module.code.strip()} if module is not None and module.admitted() else set())
        rows, reports, seen = [], {}, {}
        self.compared = reports

        def measure(name: str, cand: Candidate | None, skipped: str | None) -> None:
            if cand is None:
                rows.append({"variant": name, "candidate": None, "skipped": skipped})
                return
            if cand.id in seen:
                rows.append({"variant": name, "candidate": cand.id, "skipped": f"same solver as {seen[cand.id]}"})
                return
            seen[cand.id] = name
            try:
                self.need(f"development comparison {tag} {name}", self.expect(full))
            except BudgetExceeded as error:
                rows.append({"variant": name, "candidate": cand.id, "skipped": f"no time: {error}"})
                return
            report = self.evaluate(cand, full, f"dev-{tag}-{name}")
            reports[name] = (cand, report)
            blockers = selection.gates([report], full, known_feasible=known_feasible, sealed=sealed, policy=policy,
                                       direction=direction)
            if cand.strengthening and cand.strengthening.strip() not in allowed:
                blockers.append("invalid or unverified cuts: the strengthening is neither the parent's reviewed module "
                                "nor this line's admitted one")
            blockers += self.decomposition_blockers(cand, decomposition)
            prof = selection.profile([report], full, selection.plan(full, policy), direction, policy)
            rows.append({"variant": name, "candidate": cand.id, "origin": cand.origin, "skipped": None,
                         "sha256": self.sha_of(cand), "score": self.dev_score(report, refs, names),
                         "margin": prof["margin"], "failures": prof["failures"], "blockers": blockers}
                        | ({"strategy": (cand.metrics.get("strategy") or {}).get("variant", strategies.CONTROL)}
                           if self.strategy_on else {})
                        | ({"alns": alns.development_row(cand)}  # plan task 11: its training diagnostics (A3)
                           if self.strategy_on and alns.development_row(cand) else {}))

        for name, cand, skipped in variants:
            measure(name, cand, skipped)
        study = None
        if self.combining(line):  # plan task 13: combine only after testing each part in this comparison
            measure(hybrids.NAME, *self.hybrid_variant(tag, parent, evolved, decomposition, rows, reports))
        if self.ablation_wanted(line):  # plan task 13: the five-variant development ablation
            study = self.development_ablation(tag, line, rows, reports, dev)
            self.ablation_blockers(rows, study)
        self.component_blockers(rows)
        base = next((r for r in rows if r["variant"] == "B" and not r["skipped"]), None)
        line["variants"] = [dict(r) for r in rows]
        if dropped:
            line["variants"].append({"variant": "H*", "skipped": f"{len(dropped)} more A3 candidate(s) beyond the "
                                                                 f"{policy.finalists} best on training: {dropped[:6]}"})
        if base is None:
            line["why"] = f"{line['why']}; the parent itself could not be measured"
            return None
        qualified = sorted((r for r in rows if not r["skipped"] and r["variant"] != "B" and not r["blockers"]
                            and r["score"] - base["score"] > policy.min_gain),
                           key=lambda r: (-r["score"], -r["margin"]))
        for r in rows:
            if not r["skipped"] and r["variant"] != "B" and r not in qualified:
                r["decision"] = ("blocked: " + "; ".join(r["blockers"]) if r["blockers"] else
                                 f"development score {r['score']} not above the parent's {base['score']} by more than "
                                 f"{policy.min_gain}")
        if base["blockers"]:
            line["why"] = f"{line['why']}; the parent itself fails a development gate: {'; '.join(base['blockers'])}"
            line["default"] = None
        nominee = None
        base_report = reports["B"][1]
        for row in qualified[:2]:
            cand, report = reports[row["variant"]]
            checkpoint = "C4" if cand.strengthening and cand.strengthening != parent.strengthening else "C3"
            development = {"score": row["score"], "parent_score": base["score"], "gain": round(row["score"] - base["score"], 6),
                           "margin": row["margin"], "cases": len(dev)}
            evidence = {"candidate": report.to_dict(), "incumbent": base_report.to_dict(),
                        "table": [{k: v for k, v in r.items() if k != "sha256"} for r in rows],
                        "references": {k: v for k, v in refs.items() if k in names}, "proposed": row["variant"],
                        "threshold": policy.min_gain, "outcome": "development comparison (no validation case)",
                        "incumbent_id": parent.id, "judgement": f"development score {row['score']} vs the parent's "
                                                                f"{base['score']}",
                        "admission": module.admission if cand.strengthening and module else None}
            bound = self.decomposition_evidence(cand, decomposition)
            if bound:
                evidence["decomposition"] = bound
            try:
                review = self.review(checkpoint, a5.review_candidate, self.p, kit, parent, cand, evidence, self.ctx,
                                     checkpoint=checkpoint, formulation=self.reviewed, cases=dev, subject=cand.id,
                                     author=cand.origin, artifact=cand, **({"bind": {
                                         "proposal_sha256": bound["sha256"], "proposal_review": bound["review"],
                                         **({"ablation_sha256": ablations.digest(study)}
                                            if study is not None and row["variant"] == hybrids.NAME else {})}}
                                         if bound else {}))
            except BudgetExceeded as error:
                row["decision"] = f"unreviewed: {error}"
                break
            if review.decision == PASS:
                row["decision"] = f"nominated: A5 {checkpoint} PASS"
                nominee = self.nominee_entry(tag, row["variant"], cand, self.last_record, development=development,
                                             module=f"research/{tag}" if cand.strengthening and module else None,
                                             why=f"{row['variant']} of the {tag} parent: development score {row['score']} "
                                                 f"vs {base['score']}; A5 {checkpoint} PASS",
                                             **({"decomposition": bound["record"]} if bound else {}))
                self.remember("experiments", {"event": "nomination", "candidate": cand.id, "variant": row["variant"],
                                              "origin": cand.origin, "parent": parent.id, "decision": "nominated",
                                              "reason": nominee["why"]})
                break
            row["decision"] = f"rejected: A5 {checkpoint} {review.decision}: " + "; ".join(
                f.observation[:160] for f in review.findings[:2])
        for r in qualified:
            r.setdefault("decision", "not reviewed: ranked below the nominee" if nominee else "not reviewed")
        if nominee is None and not base["blockers"] and line.get("default") is None and base["sha256"] != self.pin.get("sha256") \
                and tag == "incumbent":
            # the incumbent copy under the current loader (a loader migration): a new artifact, so a new review
            try:
                review = self.review("C3", a5.review_candidate, self.p, kit, parent, parent,
                                     {"candidate": base_report.to_dict(), "incumbent": None,
                                      "table": [{k: v for k, v in r.items() if k != "sha256"} for r in rows],
                                      "proposed": "B", "outcome": "development comparison (no validation case)",
                                      "judgement": "the incumbent copy recomposed with the current loader "
                                                   f"(pinned bytes use {line.get('loader')})"},
                                     self.ctx, checkpoint="C3", formulation=self.reviewed, cases=dev, subject=parent.id,
                                     author=parent.origin or "A2", artifact=parent)
                if review.decision == PASS:
                    nominee = self.nominee_entry(tag, "B", parent, self.last_record, development={
                        "score": base["score"], "parent_score": base["score"], "gain": 0.0, "margin": base["margin"],
                        "cases": len(dev)}, why=f"the incumbent copy with the current loader; A5 C3 PASS")
            except BudgetExceeded as error:
                line["why"] = f"{line['why']}; no review of the recomposed copy: {error}"
        line["variants"] = [dict(r) for r in rows] + [v for v in line["variants"] if v.get("variant") == "H*"]
        if study is not None:  # plan task 13: frozen with the development evidence it was selected on
            self.freeze_ablation(line, study, nominee)
        self.event("paired", "nominee" if nominee else "no new nominee",
                   why=f"{tag}: " + (nominee["why"] if nominee else "; ".join(
                       f"{r['variant']}: {r.get('skipped') or r.get('decision') or 'parent'}" for r in rows))[:900])
        return nominee

    # ------------------------------------------------- plan task 13: the hybrid and the development ablation

    def combining(self, line: dict) -> bool:
        """The line's search followed a hybrid plan in a run with [strategy] hybrid on: HR may be built."""
        return bool(self.strategy_on and self.strategy.get("hybrid")
                    and hybrids.applies((line.get("strategy") or {}).get("variant")))

    def ablation_wanted(self, line: dict) -> bool:
        """The line's development comparison runs the five-variant ablation: [strategy] hybrid on and the line's search
        followed a strategy (alns, decomposition or hybrid), never the control."""
        return bool(self.strategy_on and self.strategy.get("hybrid")
                    and (line.get("strategy") or {}).get("variant") in ("alns", "decomposition", hybrids.VARIANT))

    @staticmethod
    def _tested_alns(rows: list[dict], reports: dict) -> tuple[str | None, Candidate | None, str]:
        """(variant, candidate, why) of the unpriced ALNS body measured in this comparison: A3's best with a valid ALNS
        layout, else the parent; one that failed a development gate is no tested fallback."""
        order = [r for r in rows if r["variant"].startswith("H") and r["variant"] not in ("HC", hybrids.NAME)]
        order += [r for r in rows if r["variant"] == "B"]
        why = []
        for row in order:
            if row.get("skipped") or row["variant"] not in reports:
                continue
            cand = reports[row["variant"]][0]
            if (cand.metrics or {}).get("decomposition") or not alns.layout(cand.solver)["ok"]:
                continue
            if row.get("blockers"):
                why.append(f"{row['variant']} failed a development gate ({'; '.join(row['blockers'])[:200]})")
                continue
            return row["variant"], cand, ""
        return None, None, "; ".join(why) or "no measured variant has a valid ALNS layout (neither A3's best nor B)"

    def hybrid_variant(self, tag: str, parent: Candidate, evolved: list[Candidate], decomposition: dict | None,
                       rows: list[dict], reports: dict) -> tuple[Candidate | None, str | None]:
        """Plan task 13, "combine methods only after testing each one": HR = A2's combination (a2.integrate_hybrid) of
        the unpriced ALNS body that passed every development gate of this comparison (A3's best, else the parent) with
        the prices of the line's ADMITTED decomposition proposal, only when R (relaxation with recovery from the same
        proposal) was measured here too. (candidate, None) or (None, why it was not built)."""
        if not decomposition or not decomposition.get("record"):
            return None, ("no approved decomposition to price the hybrid: "
                          + str((decomposition or {}).get("why") or "A4 proposed none"))
        relax = next((r for r in rows if r["variant"] == "R"), None)
        if relax is None or relax.get("skipped"):
            return None, ("relaxation with recovery (R) was not measured in this comparison"
                          + (f" ({relax['skipped']})" if relax and relax.get("skipped") else "")
                          + ": combine methods only after testing each one")
        name, body, why = self._tested_alns(rows, reports)
        if body is None:
            return None, f"no tested unpriced ALNS to combine: {why}"
        try:
            record = json.loads((self.ctx.run_dir / decomposition["record"]).read_text())
            final = next(v for v in record.get("versions") or [] if v.get("sha256") == record.get("final"))
        except (OSError, ValueError, StopIteration) as error:
            return None, f"the admitted proposal version cannot be read ({type(error).__name__})"
        if not record.get("admitted"):
            return None, "the decomposition proposal was not admitted"
        try:
            cand = self.author("a2", lambda ctx, start: a2.integrate_hybrid(self.p, self.reviewed, start, final, ctx),
                               start=body, purpose="integrate")
        except BudgetExceeded as error:
            return None, f"no time or A2 call left to combine them: {error}"
        except Exception as error:  # noqa: BLE001 - no combination: the variant is skipped with the reason
            return None, f"A2 could not combine the ALNS and the prices: {type(error).__name__}: {str(error)[:300]}"
        cand.metrics.setdefault("hybrid", {})["tested"] = {"alns": name, "relaxation": "R", "line": tag}
        self.store(cand)
        self.event("hybrid", "combined", why=f"{tag}: HR {cand.id} = {name} ({body.id}) priced by proposal "
                                             f"{final['sha256'][:12]} v{final['version']}; R measured")
        return cand, None

    def development_ablation(self, tag: str, line: dict, rows: list[dict], reports: dict, dev: list[Case]) -> dict | None:
        """Plan task 13: the five-variant ablation (fora.ablation.five) of the line's parent (B), the tested unpriced
        ALNS body with fixed and with adaptive weights, R and HR, on the line's DEVELOPMENT cases only
        (ablation.development_only; never a scored or sealed suite, never in finalize), with the [strategy] seed schedule,
        each case's one limit and the engine's caps. Its time is what the launch plan reserved for the line
        (ablation_reserve); unreserved, it runs only when the nominee reviews still fit after it. Saved as
        development/<line>/ablation.json; the line records where, the digest and each method's contribution. Returns the
        result, or None (skipped, with why in line["ablation"])."""
        if (self.ctx.settings.run or {}).get("paired_final"):
            raise RuntimeError("no development ablation on an opened comparison: nominees were frozen before "
                               "validation (plan task 13)")
        cases = ablations.development_only(list(dev))
        measured = {r["variant"]: reports[r["variant"]][0] for r in rows
                    if not r.get("skipped") and r["variant"] in reports}
        plan = self.ablation_plan(tag)
        seeds = strategies.seed_schedule(self.strategy)["variant_seeds"]
        record = {"file": f"development/{tag}/ablation.json", "seeds": [None, *seeds], "reserved": bool(plan.get("reserved")),
                  "plan": plan or None, "cases": [c.name for c in cases]}
        parent = measured.get("B")
        if parent is None:
            line["ablation"] = record | {"ran": False, "why": "the parent itself was not measured"}
            return None

        def spec(cand: Candidate) -> dict:
            proof = (cand.metrics or {}).get("decomposition") or {}
            proved = proof.get("proof") == "proved" and bool(proof.get("claims"))
            return {"body": cand.solver, "strengthening": cand.strengthening, "bound_verified": proved}

        name, body, _why = self._tested_alns(rows, reports)
        variants, missing = ablations.five_variants(
            spec(parent), alns_body=spec(body) if body is not None else None,
            relaxation=spec(measured["R"]) if "R" in measured else None,
            hybrid=spec(measured[hybrids.NAME]) if hybrids.NAME in measured else None)
        cost = (1 + len(seeds)) * len(variants) * self.nomination_stage_s(cases)
        review_s = 60.0 * float(self.ctx.settings.paired.get("nominate_minutes", 8)) / 2
        record["cost_s"] = round(cost, 1)
        try:
            self.need(f"development ablation {tag}", cost + review_s)
        except BudgetExceeded as error:
            line["ablation"] = record | {"ran": False, "why": f"no time: {error}" + (
                "" if record["reserved"] else " (the launch plan did not reserve it: it runs only on time left beyond "
                                              "the nominee reviews)")}
            self.event("ablation", "skipped", why=f"{tag}: {line['ablation']['why']}"[:600])
            return None
        started = time.time()
        # Preserve the nominee review even when a slow solver, checker or retry exhausts the estimate.
        deadline = started + self.ctx.budget.remaining_s() - review_s
        if record["reserved"] and plan.get("s"):
            deadline = min(deadline, started + float(plan["s"]))
        try:
            result = ablations.five(variants, cases, slug=self.p.slug, python=self.ctx.python, checker=self.checker,
                                    direction=self.p.direction, seeds=seeds, workers=self.ctx.workers,
                                    keep=self.ctx.run_dir / "development" / tag / "ablation",
                                    margin=float(self.policy.min_gain), missing=missing, deadline=deadline,
                                    evaluate=lambda source, batch, **kw: engine.evaluate(source, batch, **kw))
        except BudgetExceeded as error:
            line["ablation"] = record | {"ran": False, "why": f"no time: {error}"}
            self.event("ablation", "skipped", why=f"{tag}: {line['ablation']['why']}"[:600])
            return None
        except Exception as error:  # noqa: BLE001 - no evidence: an HR is then blocked, nothing else changes
            line["ablation"] = record | {"ran": False, "why": f"the ablation failed: {type(error).__name__}: "
                                                              f"{str(error)[:300]}"}
            self.event("ablation", "failed", why=f"{tag}: {line['ablation']['why']}"[:600])
            return None
        source = name if body is not None else hybrids.NAME  # without a tested ALNS body: the hybrid's, pricing off
        names = {ablations.PARENT: "B", ablations.FIXED: source, ablations.ALNS: source, ablations.RELAXATION: "R",
                 ablations.HYBRID: hybrids.NAME, ablations.PRICE_OFF: hybrids.NAME}
        result["candidates"] = {v: {"variant": names[v], "candidate": measured[names[v]].id,
                                    "sha256": self.sha_of(measured[names[v]])} for v in variants}
        result["line"], result["parent"] = tag, parent.id
        self.ctx.save(record["file"], result)
        line["ablation"] = record | {
            "ran": True, "seconds": round(time.time() - started, 1), "sha256": ablations.digest(result),
            "variants": {v: result["candidates"][v]["variant"] for v in variants}, "unavailable": result["unavailable"],
            "contributions": {k: {f: c.get(f) for f in ("variant", "against", "verdict", "pairs", "mean_score", "wins",
                                                          "losses", "worst_score", "worst_case", "why")}
                              for k, c in result["contributions"].items()}}
        self.event("ablation", "done", why=f"{tag}: " + "; ".join(
            f"{k} {c['verdict']}" for k, c in result["contributions"].items()))
        return result

    def component_blockers(self, rows: list[dict]) -> None:
        """Development evidence against a combination of measured parts: a combined run's rule (fora.team)."""

    @staticmethod
    def ablation_blockers(rows: list[dict], study: dict | None) -> None:
        """Select on development evidence: HR may be nominated only when the ablation shows that combining beats the
        stronger individual method on matched seeds (its "combination" contribution helps); each measured row shows the
        contributions that concern it."""
        found = (study or {}).get("contributions") or {}
        concern = {"B": (), "R": ("pricing",), hybrids.NAME: ("combination",)}
        alns_name = ((study or {}).get("candidates") or {}).get(ablations.ALNS, {}).get("variant")
        for row in rows:
            if row.get("skipped"):
                continue
            keys = concern.get(row["variant"], ())
            if row["variant"] == alns_name:
                keys = ("moves", "adaptation") + tuple(keys)
            if keys and found:
                row["ablation"] = {k: found[k]["verdict"] for k in keys if k in found}
            variant = {"R": ablations.RELAXATION, hybrids.NAME: ablations.HYBRID}.get(row["variant"])
            if variant and (((study or {}).get("gaps") or {}).get(variant, {}).get("bound") or {}).get("invalid"):
                row["blockers"].append("reported bound contradicts a feasible cost or independently known optimum")
            if row["variant"] != hybrids.NAME:
                continue
            if study is None:
                row["blockers"].append("no development ablation ran: a hybrid is nominated only when it beats the "
                                       "stronger individual method on matched development seeds")
                continue
            c = found.get("combination") or {}
            if c.get("verdict") == "helps" and not ablations.supports_hybrid(study):
                row["blockers"].append("the hybrid's matched development evidence is incomplete or inconsistent")
                continue
            if c.get("verdict") != "helps":
                row["blockers"].append(f"the development ablation shows {c.get('verdict')} against the stronger "
                                       f"individual method ({c.get('against')}): mean matched score "
                                       f"{c.get('mean_score')} over {c.get('pairs', 0)} pair(s); "
                                       f"{c.get('why') or 'a hybrid must beat it'}")

    def freeze_ablation(self, line: dict, study: dict, nominee: dict | None) -> None:
        """Freeze the line's development evidence and the nominee chosen on it before independent validation
        (fora.ablation.frozen): the ablation file's digest and the nominee's variant and full SHA-256 in the line record
        and the nominee entry. Finalize never runs an ablation and never tunes again."""
        frozen = ablations.frozen(study, nominee, file=line["ablation"]["file"], time=_now())
        line["ablation"]["frozen"] = frozen
        if nominee is not None:
            nominee["ablation"] = {"file": frozen["file"], "sha256": frozen["sha256"]}

    def test_audit(self) -> None:
        """The opposite-model audit of A5's test logic (fora.agents.a5_audit): once per track, in a fresh context of
        the model opposite A5 (role "audit"). Recorded in state "paired" "audit" with its binding; [paired] audit
        decides what a confirmed defect or a missing audit does to the track's nominees (fora.paired.finalize). Under
        "hold" (the default) a confirmed defect holds them UNTIL A5's tests are corrected: a5_audit.correct (A5 corrects
        its verifier once; refuted tiny expectations are corrected from the checker's verdict); the corrected kit is
        adopted and the audit counts as passed only when no confirmed finding still reproduces."""
        rec = self.st.setdefault("paired", {})
        mode = str(self.ctx.settings.paired.get("audit", AUDIT_DEFAULT)).lower()
        if mode == "off" or rec.get("audit"):
            return
        kit = self.kit
        if kit is None or not (kit.verifier or kit.tiny):
            rec["audit"] = {"decision": a5_audit.UNAVAILABLE, "why": "A5 has no tests to audit", "mode": mode}
            self.save()
            return
        started = time.time()
        try:
            result = a5_audit.audit(self.p, kit, self.ctx, out_dir=self.ctx.run_dir / "audit")
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001
            result = {"decision": a5_audit.UNAVAILABLE, "error": f"{type(error).__name__}: {str(error)[:300]}"}
        auditor = tracks.models_used(self.ctx.run_dir, ["audit"], since=started)
        checker = tracks.models_used(self.ctx.run_dir, ["a5"]) or self._models("a5")[:1]
        independent = bool(auditor) and not ({config.family(m) for m in auditor} & {config.family(m) for m in checker})
        decision = result.get("decision")
        if decision != a5_audit.UNAVAILABLE and not independent:
            decision = a5_audit.UNAVAILABLE
        correction = None
        if decision == REVISE and mode == "hold" and result.get("confirmed"):
            try:
                correction = a5_audit.correct(self.p, kit, result, self.ctx, out_dir=self.ctx.run_dir / "audit" / "correction")
            except BudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001 - uncorrected: the nominees stay held
                correction = {"corrected": False, "why": f"{type(error).__name__}: {str(error)[:300]}"}
            if correction.get("corrected") and correction.get("kit") is not None:
                self.set_kit(correction["kit"])
                self.event("audit", "A5's tests corrected", why=correction.get("why") or "")
        folder = self.ctx.run_dir / "reviews"
        record = self._reserve(folder, "AUDIT")
        record.write_text(json.dumps(result, indent=2, default=str))
        binding = {"checkpoint": "AUDIT", "record": str(record.relative_to(self.ctx.run_dir)), "decision": decision,
                   "subject": "A5's tests (invariants, verifier, tiny cases)", "author": "A5", "reviewer": "auditor",
                   "reviewer_models_used": auditor, "author_models_used": checker, "independent": independent,
                   "same_family": not independent and bool(auditor), "track": self.track, "time": _now()}
        record.with_name(record.stem + ".binding.json").write_text(json.dumps(binding, indent=2))
        rec["audit"] = {"decision": decision, "mode": mode, "record": binding["record"], "auditor": auditor,
                        "a5": checker, "independent": independent, "confirmed": len(result.get("confirmed") or []),
                        "hypotheses": len(result.get("hypotheses") or []), "error": result.get("error")}
        if correction is not None:
            rec["audit"]["correction"] = {k: correction.get(k) for k in ("corrected", "fixed", "still", "why")}
            if correction.get("corrected"):  # the tests were corrected: the audit no longer holds the nominees
                rec["audit"] |= {"decision": PASS, "audit_decision": decision, "corrected": True}
        self.event("audit", "A5's tests audited", why=f"{decision} by {auditor or 'nobody'}: "
                   f"{rec['audit']['confirmed']} confirmed, {rec['audit']['hypotheses']} hypothesis(es)")

    def close_track(self) -> None:
        """The track's shortlist is final: at most one reviewed nominee per starting point, recorded with its review
        binding and development evidence. Nothing here opens a validation suite."""
        rec = self.st.setdefault("paired", {})
        lines = rec.get("lines") or {}
        rec["nominees"] = [line["nominee"] for tag in self.LINES if (line := lines.get(tag)) and line.get("nominee")]
        rec["closed"] = _now()
        rec["calls_used"] = dict(self.ctx.budget.used)
        rec["calls_declared"] = dict(self.ctx.budget.calls)
        self.event("paired", "track closed", why=f"{len(rec['nominees'])} nominee(s): "
                   + ", ".join(f"{n['line']}/{n['variant']} {n['id']}" for n in rec["nominees"]))

    def synthetic(self, incumbent: Candidate) -> list[Case]:
        """A6: TRAIN (A2-A4 diagnostics) plus the adversarial loop against the incumbent (its source is run by the
        engine, never shown to A6): kept defeats and their twins are training data too. Datasets the baseline phase
        made (for A2's feasibility gate) are reused, so only the adversarial loop runs. Disjointness is checked by
        content against every other dataset; datasets and coverage are recorded. Returns TRAIN. A6 makes no scored
        case: the validation suites are A5's (validation_cases)."""
        source = engine.compose(incumbent.solver, incumbent.strengthening)
        stored = self.st.get("cases") or {}
        existing = {"train": [Case.from_dict(c) for c in stored.get(TRAIN, [])]} if stored.get(TRAIN) else None
        train: list[Case] = list(existing["train"]) if existing else []
        adversarial: dict = {}
        try:
            built = a6.build(self.p, self.ctx, out_dir=self.ctx.run_dir / "cases", seed=self._a6_seed(),
                             incumbent=source, **({"existing": existing} if existing else {}))
        except BudgetExceeded as error:
            if self.out_of_time():
                raise
            self.event("cases", "A6 skipped", why=str(error))
        except Exception as error:
            self.event("cases", "A6 failed", why=f"{type(error).__name__}: {str(error)[:300]}")
        else:
            adversarial = built["adversarial"]
            train = self.a6_cases(built)
            self.event("A6", "datasets", why=f"{len(built['train'])} train" + (" (made in the baseline phase)" if existing
                       else "") + f", {len(adversarial.get('train', []))} adversarial defeat(s) of "
                       f"{len(adversarial.get('rows', []))} probes, {len(self._twins(adversarial))} twin(s) as repair "
                       f"tests, in {built['seconds']:.0f} s")
        return self.record_datasets(train, adversarial)

    @staticmethod
    def _twins(adversarial: dict) -> list[Case]:
        return list(adversarial.get("twins") or adversarial.get("validation") or [])

    def a6_cases(self, built: dict) -> list[Case]:
        """Everything A6 made, as training data: its train and holdout sets, the kept defeats and their twins (a
        new seed of a failed template is a repair test, not validation). Whatever kind A6 gave a case, the
        coordinator records it as TRAIN: an A6 case never reaches a scored kind (amendment section 3)."""
        adversarial = built.get("adversarial") or {}
        cases = [*built.get("train", []), *built.get("holdout", []), *built.get("validation", []),
                 *adversarial.get("train", []), *self._twins(adversarial)]
        return [c if c.kind == TRAIN else replace(c, kind=TRAIN) for c in cases]

    def _a6_seed(self) -> int:
        return int(digest(f"{self.p.slug}/{self.ctx.run_dir.name}"), 16) % 1_000_000

    def _a6_datasets(self) -> dict | None:
        """Baseline step 1 (thread): A6's analysis, generator and TRAIN without an incumbent, so A2's feasibility
        gate has feature-rich witnessed cases before C1, then the scale ladder (scale_train, P1-b). Never fatal."""
        try:
            built = a6.build(self.p, self.ctx, out_dir=self.ctx.run_dir / "cases", seed=self._a6_seed(), incumbent=None)
        except BudgetExceeded as error:
            self.event("cases", "A6 skipped", why=f"baseline datasets: {error}")
            return None
        except Exception as error:
            self.event("cases", "A6 failed", why=f"baseline datasets: {type(error).__name__}: {str(error)[:300]}")
            return None
        return self.scale_train(built)

    def scale_train(self, built: dict, ctx: Context | None = None) -> dict:
        """Reviewer item P1-b and plan task 3: before A2 builds, TRAIN must reach the problem's real sizes and the
        STRUCTURE of its failures, not only the small cases of [data] train. A6's saved training generator adds the
        scale ladder (a6.scale_targets, a6.scale_cases): the medium and large tiers of its own size axis (level 1 =
        its SIZE_MAX, the statement's largest realistic instance), the dimensions (by path, never the bytes) of the
        registry's regression cases of this key ("near-failure": the instances earlier solvers failed; only their
        dimensions are read) and, with [data] scale_extreme > 1, a separately labelled extreme tier. Each dimension
        target is planned from bounded probes of the generator and redrawn within [data] scale_draws/scale_minutes;
        a shape the generator cannot produce is labelled MISSING and gets one new draw from a generator A6 revises
        ([data] scale_revise, role a6:scale). The cases are TRAIN of A6's lineage (the revised generator's cases with
        their own generator.py): recorded, checked disjoint from every other dataset and registered in the suite store
        like the rest of TRAIN, so A5's validation and final generators never draw them. state.json "scale" records
        per tier the target and achieved dimensions, seed, generator version, status and rejection reasons, and the
        gaps. [data] scale = false turns it off; [data] scale_regression bounds the near-failure tiers (default 2).
        The gate takes the best witnessed scale case by structure (choose_gate, [data] scale_gate). Never fatal. `ctx`:
        whose A6 revises a generator (default: the run's)."""
        data = self.ctx.settings.data or {}
        if built is None or data.get("scale", True) is False:
            return built
        cases_dir = self.ctx.run_dir / "cases"
        try:
            try:
                references = registry.regression_cases(self.ctx.settings, self.key)
            except Exception:  # noqa: BLE001 - no registry evidence: the size-axis tiers only
                references = []
            spec = built.get("spec") if isinstance(built.get("spec"), a6.Spec) else a6.load_spec(cases_dir / "a6")
            settings = a6.scale_settings(self.ctx)
            targets = a6.scale_targets(self.p, references, regression_tiers=int(data.get("scale_regression", 2)),
                                       spec=spec, extreme=settings["extreme"])
            cases, problems = a6.scale_cases(self.p, ctx or self.ctx, out_dir=cases_dir, seed=self._a6_seed(), targets=targets)
        except Exception as error:  # noqa: BLE001 - BudgetExceeded too: the small TRAIN cases stay usable
            self.event("cases", "scale ladder failed", why=f"{type(error).__name__}: {str(error)[:300]}")
            return built
        built = dict(built)
        built["train"] = [*built.get("train", []), *cases]
        records = self.scale_records()
        report = a6.scale_report(cases_dir)
        labels = {c.name: _scale_label(records.get(c.name)) for c in cases}
        tiers = [{k: row.get(k) for k in ("tier", "target", "status", "case_name", "actual", "seed", "generator",
                                          "bytes", "witness_bytes", "bytes_ratio", "missing", "revised")}
                 | {"rejections": [a.get("rejected") for a in row.get("attempts") or [] if a.get("rejected")][:4]}
                 for row in report.get("tiers") or []]
        gaps = [f"{g['tier']} {g.get('target')}: {str(g.get('why'))[:200]}" for g in report.get("gaps") or []]
        with self.lock:
            self.st["scale"] = {"targets": [{k: t.get(k) for k in ("tier", "levels", "why", "dimensions", "bytes",
                                                                    "bytes_ratio", "reference") if k in t}
                                            for t in targets],
                                "cases": labels, "tiers": tiers, "gaps": gaps,
                                "ranges": a6.scale_ranges(self.p, references, spec),
                                "growth": {k: v for k, v in (report.get("growth") or {}).items()
                                           if k in ("bytes", "witness_bytes") or v.get("nonlinear") or v.get("accelerating")},
                                "revision": {k: (report.get("revision") or {}).get(k) for k in ("calls", "adopted", "generator", "why")}
                                if report.get("revision") else None,
                                "problems": [str(x)[:300] for x in problems[:5]]}
        sizes = ", ".join(f"{c.name} ({labels.get(c.name)}, {Path(c.path).stat().st_size // 1024} KB)" for c in cases)
        self.event("cases", "scale ladder", why=f"{len(cases)} TRAIN case(s) for {len(targets)} tier(s) before A2 "
                   f"builds: {sizes or 'none'}" + (f"; MISSING tiers: {gaps[:3]}" if gaps else "")
                   + (f"; problems: {problems[:2]}" if problems else ""))
        return built

    def scale_records(self) -> dict[str, dict]:
        """Generation records of the scale ladder's cases: A6's training folder and the revised scale generator's."""
        cases_dir = self.ctx.run_dir / "cases"
        records = instances.records(cases_dir / "train") | instances.records(cases_dir / "scale")
        for folder in cases_dir.glob("scale-r[0-9]*"):
            records.update(instances.records(folder))
        return records

    def record_datasets(self, train: list[Case], adversarial: dict) -> list[Case]:
        """Drop cases repeating another dataset (name or content), record TRAIN in state.json and in the suite store
        (overlap checks), write coverage.json. Returns the kept TRAIN cases."""
        others = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress] if self.kit else list(self.p.public)
        train, dropped = _disjoint([c if c.kind == TRAIN else replace(c, kind=TRAIN) for c in train], others)
        self.st.setdefault("cases", {})[TRAIN] = [c.to_dict() for c in train]
        datasets = self.st.setdefault("datasets", {})
        datasets["train"] = _dataset("A6", "A2-A4 diagnostics only (A3/A4 search, A2's feasibility gate); 0% of the "
                                     "promotion score", train)
        datasets["adversarial"] = {"probes": len(adversarial.get("rows", [])),
                                   "kept": [c.name for c in adversarial.get("train", [])],
                                   "twins": [c.name for c in self._twins(adversarial)],
                                   "minutes": adversarial.get("minutes"), "calls": adversarial.get("calls"),
                                   "record": "cases/adversarial/adversarial.json"}
        if dropped:
            datasets["overlaps_dropped"] = sorted(set(datasets.get("overlaps_dropped") or []) | set(dropped))
        self.register(train)
        self.event("cases", "synthetic", why=f"{len(train)} train" + (f"; dropped duplicates {dropped}" if dropped else ""))
        self.coverage()
        return train

    # ----------------------------------------------------------------- validation suites (amendment P0·3)

    def suite_settings(self) -> dict:
        return dict(((self.ctx.settings.data or {}).get("suites")) or {})

    def suite_minimum(self, kind: str) -> int:
        key = {VALIDATION: "validation_min", ADV_VALIDATION: "adversarial_min", suites.FINAL: "final_min"}[kind]
        try:
            return max(1, int(self.suite_settings().get(key, suites.MINIMUM[kind])))
        except (TypeError, ValueError):
            return suites.MINIMUM[kind]

    def _next_draw(self, kind: str) -> int:
        with self.lock:
            draws = self.st.setdefault("suites", {}).setdefault("draws", {})
            n = int(draws.get(kind, 0))
            draws[kind] = n + 1
            return n

    def suite_job(self, kind: str, verifier=None, *, write: bool = True) -> tuple[list[Case], dict]:
        """One draw from A5's generator for a validation suite kind (thread-safe; never raises but on budget)."""
        draw = self._next_draw(kind)
        try:
            return a5.draw_suite(self.p, self.kit, self.ctx, kind, draw=draw, write=write, verifier=verifier)
        except BudgetExceeded as error:
            self.event("suites", "draw skipped", why=f"{kind} draw {draw}: {error}")
        except Exception as error:  # noqa: BLE001
            self.event("suites", "draw failed", why=f"{kind} draw {draw}: {type(error).__name__}: {str(error)[:300]}")
        return [], {}

    def case_features(self, cases: list[Case]) -> tuple[dict[str, dict], list[dict]]:
        """Per case the features it actually exercises (schema features and, with A6's analysis, the statement's)
        and its size against the largest public instance; and the feature list. Measurement only."""
        spec_file = self.ctx.run_dir / "cases" / "a6" / "spec.json"
        detector_file = self.ctx.run_dir / "cases" / "a6" / "detector.py"
        try:
            spec = json.loads(spec_file.read_text()) if spec_file.is_file() else {}
        except (OSError, ValueError):
            spec = {}
        statement = [f for f in spec.get("features", []) if f.get("source") == "statement"]
        detector = detector_file.read_text() if detector_file.is_file() else None
        try:
            return coverage.case_features(self.p, self.ctx, cases, features=statement, detector=detector)
        except Exception as error:  # noqa: BLE001 - advisory
            self.ctx.log(f"suites: feature measurement failed: {type(error).__name__}: {error}")
            return {}, []

    def freeze_suite(self, kind: str, cases: list[Case], info: dict, *, purpose: str,
                     made_by: dict[str, dict] | None = None) -> list[Case]:
        """Check and freeze a drawn suite in the store (verified witnesses only, no input seen before under any
        role, run or track, no generator that made training cases; the features each case exercises recorded).
        `made_by`: the generator of each case another generator made than `info`'s (Store.freeze). Returns its
        cases ([] when rejected)."""
        meta = self.st.setdefault("suites", {}).setdefault("log", [])
        if not cases:
            self.event("suites", "no cases", why=f"{kind}: A5's draw gave no case ({(info or {}).get('error', '')[:200]})")
            meta.append({"kind": kind, "status": "empty", "time": _now(), "why": (info or {}).get("error")})
            return []
        measured, features = self.case_features(cases)
        per_case = {c.name: dict(((info or {}).get("cases") or {}).get(c.name) or {}) | measured.get(c.name, {})
                    for c in cases}
        generator = {k: (info or {}).get(k) for k in ("role", "family", "construction", "independent_of", "version",
                                                      "path", "seed", "draw", "knobs")}
        try:
            frozen = self.suite_store.freeze(kind, cases, run=self.run_key, track=self.track, generator=generator,
                                       info=per_case, minimum=self.suite_minimum(kind), purpose=purpose,
                                       made_by=made_by)
        except suites.EmptySuite as error:
            self.event("suites", "rejected", why=str(error)[:500])
            meta.append({"kind": kind, "status": "rejected", "time": _now(), "why": str(error)[:300]})
            return []
        record = frozen["suite"]
        kept = frozen["cases"]
        required = [f["id"] for f in features if f.get("required", True) and f.get("kind") in coverage.REQUIRED_KINDS]
        counts = {f["id"]: sum(1 for c in kept if f["id"] in (measured.get(c.name) or {}).get("features", []))
                  for f in features}
        gaps = [fid for fid in required if not counts.get(fid)]
        self.suite_store.annotate(record["id"], features=counts, gaps=gaps)
        meta.append({"id": record["id"], "kind": kind, "status": "frozen", "time": _now(), "cases": len(kept),
                     "minimum": record["minimum"], "sufficient": record["sufficient"], "dropped": len(frozen["dropped"]),
                     "witnessed": len(kept), "generator": generator.get("version"), "gaps": gaps})
        if frozen["dropped"]:
            datasets = self.st.setdefault("datasets", {})
            datasets["overlaps_dropped"] = sorted(set(datasets.get("overlaps_dropped") or []) | {
                n for n, why in frozen["dropped"].items() if why.startswith(("seen before", "duplicate"))})
        self.event("suites", "frozen", why=f"{kind} {record['id']}: {len(kept)} case(s) (minimum {record['minimum']}"
                   + ("" if record["sufficient"] else ", INSUFFICIENT") + f"), {len(frozen['dropped'])} dropped"
                   + (f"; features no case exercises: {gaps}" if gaps else "") + f"; {purpose}")
        self.save()
        return kept

    def sync_decisions(self) -> None:
        """Retire every suite a recorded comparison decision (state.json "decisions") lists."""
        try:
            retired = self.suite_store.sync_decisions(self.st.get("decisions"))
        except Exception as error:  # noqa: BLE001
            self.ctx.log(f"suites: decision sync failed: {type(error).__name__}: {error}")
            return
        if retired:
            self.event("suites", "retired", why=f"suites listed by a decision: {retired}")

    def validation_cases(self, *, purpose: str = "comparison", write: bool = True) -> list[Case]:
        """The scored cases of the next comparison: the open (frozen, unretired, never run) ordinary and adversarial
        validation suites of this run, each drawn fresh from A5's generators when the last one was retired, used or
        rejected. Every case carries expected["suite_id"] and expected["witness_objective"] (its common reference,
        fixed at freezing, before any contender runs). Recorded in state "suites"."""
        self.sync_decisions()
        out: list[Case] = []
        meta = self.st.setdefault("suites", {})
        meta["open"] = {}
        for kind in suites.SCORED_KINDS:
            found = self.suite_store.available(kind, run=self.run_key, track=self.track)
            cases = found[1] if found else []
            tries = 0
            while not cases and tries < 2:
                tries += 1
                drawn, info = self.suite_job(kind, write=write)
                cases = self.freeze_suite(kind, drawn, info, purpose=purpose) if drawn else []
            if not cases:
                self.event("suites", "missing", why=f"no {kind} suite for the {purpose}: the comparison has to hold "
                           "or replace the test (amendment section 4)")
                continue
            sid = cases[0].expected["suite_id"]
            meta["open"][kind] = sid
            out += cases
        out, dropped = suites.honest(out, self.suite_store)
        if dropped:
            self.event("suites", "label check", why=f"dropped {dropped}")
        self.st.setdefault("cases", {})[VALIDATION] = [c.to_dict() for c in out if c.kind == VALIDATION]
        self.st["cases"][ADV_VALIDATION] = [c.to_dict() for c in out if c.kind == ADV_VALIDATION]
        datasets = self.st.setdefault("datasets", {})
        datasets["validation"] = _dataset("A5", "ordinary validation suite: 70% of the promotion score; never the "
                                          "searches", [c for c in out if c.kind == VALIDATION]) | {"suite": meta["open"].get(VALIDATION)}
        datasets["adversarial_validation"] = _dataset("A5", "adversarial validation suite: 30% of the promotion score; "
                                                      "never the searches", [c for c in out if c.kind == ADV_VALIDATION]) \
            | {"suite": meta["open"].get(ADV_VALIDATION)}
        self.save()
        return out

    def labelled(self, cases: list[Case]) -> list[Case]:
        """A comparison's case list after the label check (fora.suites.honest): a case of a scored kind that is not
        a member of an open suite never reaches the comparison."""
        try:
            kept, dropped = suites.honest(cases, self.suite_store)
        except Exception as error:  # noqa: BLE001
            self.ctx.log(f"suites: label check failed: {type(error).__name__}: {error}")
            return [c for c in cases if c.kind not in suites.SCORED_KINDS]
        if dropped:
            self.event("suites", "label check", why=f"dropped from the comparison: {dropped}")
        return feasibility.advise(kept) if combined.advisory(self.ctx.settings) else kept

    def close_suites(self) -> None:
        """After the comparison decision: retire every suite a contender ran (one comparison per suite; a decision
        record retires it too), then disclose the feasibility failures any contender had on it as regression cases
        (only now, after the decision) and leave the next comparison to draw fresh suites."""
        meta = self.st.setdefault("suites", {})
        handed = dict(meta.get("open") or {})
        self.sync_decisions()
        for kind, sid in handed.items():
            try:
                record = self.suite_store.suite(sid)
                if not record or not suites.Store.used(record):
                    continue  # no contender ran it: it stays open for the next comparison
                when = (self.comparison or {}).get("time") or _now()
                self.suite_store.retire(sid, by=f"comparison:{self.run_key}:{when}", why="one comparison per suite")
                index = {row["name"]: suites.Store.case_of(row) for row in record["cases"]}
                failing = sorted({r.case for rep in self.reports.values() for r in rep.results if r.case in index
                                  and r.measured and r.status != CHECKER_ERROR
                                  and feasibility.classify(r, index[r.case], direction=self.p.direction)["class"]
                                  in feasibility.FEASIBILITY})
                if failing and self.kit is not None:
                    kit = a5.disclose_cases(self.kit, [index[n] for n in failing], self.ctx,
                                            why=f"feasibility failure on {kind} suite {sid}, disclosed after its decision")
                    self.set_kit(kit)
                    self.suite_store.disclose(sid, failing)
                self.event("suites", "closed", why=f"{kind} {sid} retired after one comparison"
                           + (f"; {len(failing)} failing case(s) moved into regression" if failing else ""))
            except Exception as error:  # noqa: BLE001 - never lose the decision over the record
                self.ctx.log(f"suites: closing {sid} failed: {type(error).__name__}: {error}")
        meta["open"] = {k: v for k, v in (meta.get("open") or {}).items() if k not in handed}
        for key in (VALIDATION, ADV_VALIDATION):
            self.st.setdefault("cases", {})[key] = []
        self.save()

    # ----------------------------------------------------------------- feasibility gate (improvement 6)

    def gate_size(self) -> int:
        try:
            return max(0, int((self.ctx.settings.data or {}).get("gate", 0)))
        except (TypeError, ValueError):
            return 0

    def choose_gate(self, train: list[Case]) -> None:
        """A2's feasibility gate: up to [data] gate witnessed TRAIN cases, those with every optional feature
        active first (A6's records), then the smallest (they run at every A2 attempt, C1 and C2). P1-b and plan task 3:
        then up to [data] scale_gate (default 1) witnessed scale-ladder cases chosen by STRUCTURE: a tier whose target
        the case achieved, the disclosed failures' shape (near-failure) first, then large, extreme and medium, the
        closest to its target shape, then the largest. A case labelled undersized never stands in for its tier (a
        small survivor cannot satisfy a large tier); an overshooting one counts only as extreme."""
        records = self.scale_records()

        def rich(case: Case) -> bool:
            levels = (records.get(case.name) or {}).get("levels") or {}
            return levels.get("features", "all") != "none"

        def size(case: Case) -> int:
            try:
                return Path(case.path).stat().st_size
            except OSError:
                return 1 << 62

        def scaled(case: Case) -> bool:
            return bool((records.get(case.name) or {}).get("tier")) or case.name.startswith("scale-")

        def rank(case: Case) -> tuple:
            record = records.get(case.name) or {}
            label = _scale_label(record)
            priority = SCALE_PRIORITY.get(label, len(SCALE_PRIORITY))
            return (priority, _shape_error(record), -size(case))

        witnessed = [c for c in train if feasibility.known_feasible(c)]
        chosen = sorted([c for c in witnessed if not scaled(c)], key=lambda c: (not rich(c), size(c)))[:self.gate_size()]
        try:
            extra = max(0, int((self.ctx.settings.data or {}).get("scale_gate", 1))) if self.gate_size() else 0
        except (TypeError, ValueError):
            extra = 1
        # an undersized survivor never stands in for its tier; a scale-* case without a record (older runs) comes last
        usable = [c for c in witnessed if scaled(c) and (_scale_label(records.get(c.name)) in SCALE_PRIORITY
                                                         or _scale_label(records.get(c.name)) is None)]
        chosen += sorted(usable, key=rank)[:extra]
        self.st["gate"] = [c.name for c in chosen]
        self.event("gate", "feasibility gate", why=f"{len(chosen)} feature-rich witnessed TRAIN case(s) for A2 before "
                   f"C1: {self.st['gate']}" if chosen else "no witnessed TRAIN case: A2 builds without the gate")

    def gate_cases(self) -> list[Case]:
        names = list(self.st.get("gate") or [])
        stored = {c["name"]: c for c in (self.st.get("cases") or {}).get(TRAIN, [])}
        return [Case.from_dict(stored[n]) for n in names if n in stored and Path(stored[n]["path"]).is_file()]

    @staticmethod
    def _gate_note(cand: Candidate) -> str:
        gate = (cand.metrics or {}).get("gate") or {}
        if not gate.get("cases"):
            return ""
        failed = gate.get("failed") or []
        return f"; feasibility gate {len(gate['cases']) - len(failed)}/{len(gate['cases'])}" + (
            f" (failed {failed})" if failed else "")

    # ----------------------------------------------------------------- blocking regression cases (improvement 14)

    def block_mode(self) -> str:
        mode = str(((self.ctx.settings.data or {}).get("adversary") or {}).get("block", "feasibility")).lower()
        return mode if mode in ("feasibility", "all", "none") else "feasibility"

    def block_defeats(self) -> list[Case]:
        """A6 defeats with a planted witness become regression cases ([data.adversary] block): "feasibility"
        (default) keeps the empty, failed and timeout defeats (an answer that scores 0 on a feasible instance),
        "all" also the quality-only gap defeats (which never block: only a feasibility failure on a regression
        case does), "none" keeps them as TRAIN/VALIDATION evidence only."""
        mode = self.block_mode()
        if mode == "none" or self.kit is None:
            return []
        taken = {c.name for c in (*self.kit.tiny, *self.kit.regression, *self.kit.stress)}
        hashes = {_sha(c.path) for c in self.kit.regression}
        fresh = []
        for row in (self.st.get("cases") or {}).get(TRAIN, []):
            case = Case.from_dict(row)
            expected = dict(case.expected or {})
            defeat = expected.get("defeat")
            if expected.get("feasible") is not True or not defeat:
                continue
            if mode == "feasibility" and defeat not in a6.FEASIBILITY_DEFEATS:
                continue
            name = f"block-{case.name}"
            if name in taken or _sha(case.path) in hashes:
                continue
            expected |= {"blocking": defeat in a6.FEASIBILITY_DEFEATS, "source": "A6",
                         "why": f"A6 defeat ({defeat}) with a planted witness: {str(expected.get('why', ''))[:200]}"}
            fresh.append(replace(case, name=name, kind=REGRESSION, expected=expected))
            taken.add(name)
        if fresh:
            self.set_kit(replace(self.kit, regression=[*self.kit.regression, *fresh]))
            self.event("repair", "blocking regression cases",
                       why=f"A6 defeats kept as regression cases ({mode}): {[c.name for c in fresh]}")
        return fresh

    def required_set(self) -> tuple[tuple[Case, ...], dict]:
        """The one required regression list of a release (required_regressions): the registry's suite, this run's
        kit, then every kit in self.regression_kits (the other track of a paired run)."""
        kits = [("kit", self.kit), *self.regression_kits]
        return required_regressions(self.p, self.ctx.settings, kits, reserved={c.name for c in self.p.public},
                                    base=self.required_base)

    def blocking_failures(self, report: Report, cases=None) -> list[str]:
        """Known-feasible regression cases (a planted witness, A5's enumeration, a disclosed witnessed stress
        case) on which the report shows a feasibility failure: empty or near-empty decisions, a checker
        rejection, a crash, a timeout or no usable output. Such a candidate cannot be promoted or released (it
        would score 0 there). A regression case of unknown feasibility never blocks here. `cases`: the regression
        list to judge (C5: the required list), default the kit's."""
        source = list(cases) if cases is not None else (self.kit.regression if self.kit else [])
        blocking = [c for c in source if feasibility.blocks(c)]
        return selection.feasibility_failures([report], blocking, known_feasible={c.name for c in blocking},
                                              direction=self.p.direction)

    def enforce_blocking(self, review: Review, report: Report) -> Review:
        """A PASS or HOLD cannot stand while a regression case fails for feasibility (deterministic, A2-owned
        unless A5 attributed it otherwise)."""
        blocked = self.blocking_failures(report)
        if not blocked or review.decision == REVISE:
            return review
        rows = {r.case: r for r in report.results}
        index = {c.name: c for c in self.kit.regression}
        findings = list(review.findings)
        for name in blocked:
            r = rows[name]
            info = feasibility.classify(r, index[name], direction=self.p.direction)
            findings.append(Finding(observation=f"{name} [regression]: {feasibility.describe(info['class'])} "
                                                f"(status {r.status}: {r.message[:200]}) on a known-feasible blocking "
                                                "regression case.", owner="A2", severity="critical",
                                    witness=index[name].path, retest=f"Rerun {name} and all regression cases."))
        feedback = dict(review.feedback)
        feedback["A2"] = (feedback.get("A2", "") + "\n" if feedback.get("A2") else "") + \
            f"Blocking regression cases fail for feasibility: {blocked}. Feasibility first (contract point 4a)."
        self.event(review.checkpoint, "blocked", why=f"{review.decision} overruled: feasibility failures on blocking "
                   f"regression cases {blocked}")
        return replace(review, decision=REVISE, findings=findings, feedback=feedback)

    def note_attempt(self, repair: str | None, owners: set[str], cand: Candidate, review: Review, report: Report) -> None:
        """Every routed attempt of a failure-driven repair is recorded (state "repairs", last entry)."""
        if not repair or not self.st.get("repairs"):
            return
        failing = sorted({r.case for r in report.results if not r.ok} | set(self.blocking_failures(report)))
        self.st["repairs"][-1].setdefault("attempts", []).append(
            {"time": _now(), "candidate": cand.id, "checkpoint": review.checkpoint, "decision": review.decision,
             "owners": sorted(owners), "failing": [n for n in failing if n in self._shareable()][:20]})
        self.save()

    def _shareable(self) -> set[str]:
        """Case names that may appear in shared records (never undisclosed stress names)."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        stored = self.st.get("cases") or {}
        return {c.name for c in (*self.p.public, *kit.tiny, *kit.regression)} | \
            {c["name"] for c in stored.get(TRAIN, [])}

    def attribute(self, incumbent: Candidate, failing: list[Case]) -> tuple[str, Candidate]:
        """Who owns the incumbent's failures on blocking cases, by ablation: A4 when they disappear without its
        strengthening module; A3 when the frozen baseline (its parent line) passes them; else A1/A2, whom A5's
        C2 review attributes. Returns (owner, the candidate the repair loop starts from)."""
        if incumbent.strengthening:
            plain = replace(incumbent, strengthening=None, origin="A2", parent=incumbent.id, metrics={})
            report = self.evaluate(plain, failing, "repair-ablation-a4", reuse=True)
            if not self.blocking_failures(report) and report.all_ok():
                return "A4", plain
        decomposed = (incumbent.metrics or {}).get("decomposition")
        if decomposed and incumbent.parent:  # plan task 12: the parent, without the integrated decomposition
            path = self.ctx.run_dir / "solutions" / str(incumbent.parent) / "candidate.json"
            if path.is_file():
                plain = Candidate.from_dict(json.loads(path.read_text()))
                report = self.evaluate(plain, failing, "repair-ablation-a4-decomposition", reuse=True)
                if not self.blocking_failures(report) and report.all_ok():
                    return "A4", plain
        base = self.st.get("baseline") or {}
        if "A3" in (incumbent.origin or "") and base.get("id") and base["id"] != incumbent.id:
            baseline = self.candidate(base)
            report = self.evaluate(baseline, failing, "repair-ablation-a3", reuse=True)
            if not self.blocking_failures(report) and report.all_ok():
                return "A3", baseline
        return "A1/A2", incumbent

    def repair_failures(self, incumbent: Candidate) -> Candidate:
        """Improvement 14: when the incumbent fails a blocking regression case (A6 defeats with a planted witness,
        A5's reproduced witnesses, disclosed stress failures), route the counterexamples to their author and loop
        (develop in repair mode: C2 review, owner routing, same_failure_limit, back to the model, then up to
        [budget] repair_switches other methods) until a repaired candidate passes C2 and C5 or the budget is spent.
        A resolved repair replaces the baseline and the incumbent (the old ones stay in "verified"); otherwise the
        previous incumbent is restored and the failure is recorded as unresolved. Returns the incumbent."""
        cases = [c for c in (self.kit.regression if self.kit else []) if feasibility.blocks(c)]
        if not cases:
            return incumbent
        self.need("repair check", self.estimate(cases))
        report = self.evaluate(incumbent, cases, "repair-check", reuse=True)
        self.learn(incumbent, report, stage="repair-check", label="repair-check")
        failing_names = self.blocking_failures(report)
        if not failing_names:
            self.event("repair", "nothing to repair", why=f"incumbent {incumbent.id} passes {len(cases)} regression case(s)")
            return incumbent
        failing = [c for c in cases if c.name in failing_names]
        owner, start = self.attribute(incumbent, failing)
        sources = sorted({(c.expected or {}).get("source") or ("A5" if "reproduced" in str((c.expected or {}).get("why"))
                                                                  else "regression") for c in failing})
        why = f"incumbent {incumbent.id} fails blocking cases {failing_names} (owner {owner})"
        sha = self.sha_of(incumbent)
        entry = {"time": _now(), "incumbent": incumbent.id, "sha256": sha, "failing": failing_names, "sources": sources,
                 "owner": owner, "start": start.id, "attempts": [], "outcome": "running"}
        self.st.setdefault("repairs", []).append(entry)
        # A confirmed blocking feasibility failure of these exact bytes: they lose submission eligibility now, for
        # good (amendment section 5); the repair can only produce a NEW hash, which must pass C2 and C5.
        self.suspend_hash(sha, f"confirmed feasibility failure on blocking regression cases {failing_names}",
                          witnesses=failing, candidate=incumbent.id)
        self.event("repair", "start", why=why)
        if owner == "A4":
            self.st["hypotheses"].append({"module": "strengthening of " + incumbent.id, "families": {},
                                          "why": f"excluded: the solver fails {failing_names} only with the module",
                                          "witness": [c.path for c in failing][:3]})
            self.remember("mathematics", {"event": "module excluded", "candidate": incumbent.id, "conjecture": True,
                                          "witness": [c.path for c in failing][:3],
                                          "reason": "feasibility failure on blocking regression cases"})
        elif owner == "A3":
            self.remember("experiments", {"event": "repair", "candidate": incumbent.id, "origin": incumbent.origin,
                                          "decision": "reverted to the baseline line",
                                          "reason": f"A3 change fails {failing_names}; the cases are A3 training evidence"})
        previous = {"baseline": self.st.get("baseline"), "incumbent": self.st.get("incumbent")}
        released = lambda: (self.st.get("incumbent") or {}).get("id") != previous["incumbent"]["id"] and \
            bool((self.st.get("incumbent") or {}).get("released") or (self.st.get("incumbent") or {}).get("deferred")) and \
            (self.st.get("incumbent") or {}).get("published") is not False  # noqa: E731  (kept out: lost the release head-to-head)
        method = next((m for m in (self.reviewed.methods if self.reviewed else []) if m.name == start.method), None) or \
            Method(name=start.method or "incumbent", family="", plan="", applies="", resources="", reproducible="",
                   experiment="", uses_mip=start.uses_mip)
        switches = max(0, int(self.b.get("repair_switches", 1)))
        try:
            frozen = self.develop(method, start=start, repair=why)
            while not released() and not frozen and switches > 0 and not self.out_of_time():
                switches -= 1
                nxt = self.next_method(self.st["methods"]["tried"])
                if nxt is None:
                    break
                self.st["methods"]["tried"].append(nxt.name)
                self.event("repair", "method switch", why=f"next method {nxt.name} for the failing cases")
                frozen = self.develop(nxt, repair=why)
        except BudgetExceeded as error:
            self.event("repair", "budget", why=str(error))
        if released():
            entry["outcome"] = "resolved"
            entry["candidate"] = self.st["incumbent"]["id"]
            self.st["verified"].append(previous["incumbent"])
            self.event("repair", "resolved", why=f"{incumbent.id} -> {entry['candidate']}: passes every regression case, "
                       "C2 and C5")
            self.remember("failures", {"event": "repair", "owner": owner, "failing": failing_names,
                                       "candidate": entry["candidate"], "outcome": "resolved"})
        else:
            entry["outcome"] = "unresolved"
            self.st["baseline"], self.st["incumbent"] = previous["baseline"], previous["incumbent"]
            reason = f"failure-driven repair unresolved: {why}"
            if reason not in self.st["unresolved"]:
                self.st["unresolved"].append(reason)
            self.event("repair", "unresolved", why=f"{why}; incumbent {incumbent.id} kept as this run's parent, "
                       "suspended for submission (candidates failing the blocking cases cannot be promoted)")
            self.fallback(f"repair budget spent: {why}")  # an earlier eligible version, rechecked, or unresolved
        entry["finished"] = _now()
        self.save()
        return self.candidate(self.st["incumbent"])

    def coverage(self, final: list[Case] | None = None) -> None:
        """Write coverage.json (features exercised per dataset, scale reached, witness rate, gaps). Advisory:
        a failure is logged, never fatal. Holds counts only, so sealed names stay out of it."""
        try:
            run, private = self.ctx.run_dir, self.ctx.private_root / "a5_private"
            spec_file, detector_file = run / "cases" / "a6" / "spec.json", run / "cases" / "a6" / "detector.py"
            spec = json.loads(spec_file.read_text()) if spec_file.is_file() else {}
            features = [f for f in spec.get("features", []) if f.get("source") == "statement"]
            detector = detector_file.read_text() if detector_file.is_file() else None
            stored = self.st.get("cases") or {}
            kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
            datasets = {"tiny": list(kit.tiny), "train": [Case.from_dict(c) for c in stored.get(TRAIN, [])],
                        "validation": self.latest_suite(VALIDATION), "adversarial_validation": self.latest_suite(ADV_VALIDATION),
                        "stress": list(kit.stress), "regression": list(kit.regression)}
            if final is not None:
                datasets["final_stress"] = list(final)
            records = {}
            for folder in (run / "cases/train", run / "cases/holdout", run / "cases/adversarial", private / "cases"):
                records |= instances.records(folder)
            for found in sorted((private / "suites").glob("*/*/records.json")):
                records |= instances.records(found.parent)
            for folder in sorted((private / "final").glob("*")) if (private / "final").is_dir() else []:
                records |= instances.records(folder)
            rows_file = private / "coverage-rows.json"  # measurements, keyed by (sealed) names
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

    def latest_suite(self, kind: str) -> list[Case]:
        """The cases of this run's latest frozen or retired suite of `kind` (coverage report; counts only)."""
        try:
            rows = [s for s in self.suite_store.suites(run=self.run_key, kind=kind) if s["status"] in ("frozen", "retired")
                    and s.get("track") == self.track]
        except Exception:  # noqa: BLE001
            return []
        return [suites.Store.case_of(row) for row in rows[-1]["cases"]] if rows else []

    def strategy_selection(self, parent: Candidate, formulations: list, *, tag: str = "", labels=None) -> dict:
        """Plan task 10 (enabled runs only): the strategy a search from `parent` follows (fora.strategy.select: the
        plan of the parent's method in the first of `formulations` with one, else the primary plan; "control" without
        a plan, for a family disabled in this run, or for a parent without safe edit boundaries), recorded in state.json
        "strategy" "searches" and as an event."""
        sel = strategies.select(parent, formulations, self.strategy, labels=labels)
        row = {"time": _now(), "line": tag or None, "parent": parent.id, "method": parent.method,
               "variant": sel["variant"], "selected": sel["selected"], "plan_sha256": sel["plan_sha256"],
               "source": sel["source"], "safe": sel["boundaries"]["safe"], "why": sel["why"]}
        with self.lock:
            record = self.st.setdefault("strategy", {"version": strategies.PLAN_VERSION, "settings": dict(self.strategy)})
            record.setdefault("searches", []).append(row)
        self.event("strategy", sel["variant"], why=(f"{tag}: " if tag else "") + sel["why"][:600])
        return sel

    @staticmethod
    def completed_iterations(folder: Path, started: float) -> int | None:
        """Read actual OpenEvolve completions, including restarts. Never infer counts from iteration grants.
        An older result left by an interrupted invocation is not evidence for the current search."""
        counts = []
        for path in (folder / "result.json", *folder.glob("restart-*/result.json")):
            result = evolve_store.read_json(path)
            if not isinstance(result, dict) or not isinstance(result.get("time"), (int, float)) or result["time"] < started:
                continue
            for phase in result.get("phases") or []:
                if isinstance(phase, dict) and not phase.get("skipped"):
                    completed = phase.get("completed")
                    if type(completed) is not int or completed < 0:
                        return None
                    counts.append(completed)
        return sum(counts) if counts else None

    def searches(self, base: Candidate, cases: list[Case], refs: dict, known: dict,
                 selection: list[Case], *, tag: str = "", reserve: float | None = None, window: float | None = None,
                 iterations: tuple[int, int] | None = None, note: str = "",
                 floor: float | None = None, strategy: dict | None = None) -> tuple[list[Candidate], list]:
        """A3 and A4 from the same frozen parent in two threads. A paired run calls it once per starting point
        (`tag`: its own evolution/<tag>/ and research/<tag>/ folders, populations and seeds), with that line's
        `reserve` (its development comparison), its window (fora.track_lines: protected part included) and its share
        of the iterations; `note` says how the window was set (logged when the search cannot start); `floor`: the
        smallest window worth starting (default SEARCH_MIN_S; a paired line passes fora.track_lines.floor_of its
        protected window, so a deliberately reduced window is used, not refused). What actually ran is kept in
        `search_record` (ran or why not, the window, iterations given, candidates, start and end).

        Plan task 10, only when [strategy] is on: `strategy` (a paired line passes its selection; else
        strategy_selection from the reviewed formulation) goes to A3 (every round) and A4 and into `search_record`.
        With every switch off neither receives one: the control's calls, unchanged."""
        ctx, b = self.ctx, self.b
        if self.strategy_on and strategy is None:
            strategy = self.strategy_selection(base, [self.reviewed], tag=tag)
        planned = {"strategy": strategy} if self.strategy_on and strategy is not None else {}
        self.search_record = {"ran": False, "why": None, "window_s": None, "iterations": None,
                              "attempted": False, "failures": {},
                              "candidates": {"a3": 0, "a4": 0}, "started": _now(), "ended": None}
        evolution_dir = ctx.run_dir / "evolution" / tag if tag else ctx.run_dir / "evolution"
        research_dir = ctx.run_dir / "research" / tag if tag else ctx.run_dir / "research"
        try:
            applicable = bool(a4.applicable(base))
        except Exception as error:
            applicable = False
            self.ctx.log(f"a4.applicable failed: {type(error).__name__}: {error}")
        # Plan task 12: A4's decomposition path, apart from the cut search (only when [strategy] is on)
        decomposable = bool(planned) and a4.decomposition_applicable(base, strategy)
        self.proposals = []
        iterations3 = int(b.get("evolution_iterations", 16)) if iterations is None else int(iterations[0])
        iterations4 = int(b.get("research_iterations", 10)) if iterations is None else int(iterations[1])
        if not applicable and not decomposable:  # neither A4 path: A3 gets A4's share (the only reassignment)
            iterations3 += iterations4
            budget = ctx.budget  # the searches have not started: no concurrent charges yet
            spare = budget.left("a4")
            if 0 < spare < 10**9 and "a3" in budget.calls:
                budget.calls["a3"] += spare
                budget.calls["a4"] = budget.used.get("a4", 0)
            self.event("A4", "not applicable", why=f"no MIP model export / cut hook; A3 gets {iterations3} iterations")
        elif not applicable:
            self.event("A4", "decomposition only", why="no MIP model export / cut hook; A4 keeps its share for the "
                       "decomposition proposal (A1's plan selects decomposition)")
        # Leave room for the progressive comparison (screen, full runs, reruns) and the decisions afterwards.
        reserve = self.compare_reserve(selection) if reserve is None else float(reserve)
        whole = ctx.budget.remaining_s() - reserve
        window = whole if window is None else min(float(window), whole)
        minimum = SEARCH_MIN_S if floor is None else max(0.0, float(floor))
        search = combined.author_policy(ctx.settings)
        if search and search.iterative_search and iterations3 > 0:
            # The phase has a hard call allocation and a wall clock. Avoid a smaller population-era cap.
            available = ctx.budget.left("a3")
            if available < 10**9:
                iterations3 = available
            self.search_record.update(a3_mode="iterative")
        self.search_record.update(window_s=round(max(window, 0.0), 1),
                                  iterations={"a3": iterations3, "a4": iterations4 if applicable else 0})
        if planned:
            self.search_record["strategy"] = {k: strategy.get(k) for k in ("variant", "selected", "plan_sha256",
                                                                          "method", "source", "parent", "why")}
            self.search_record["a4_paths"] = {"cuts": applicable, "decomposition": decomposable}
        if window < minimum or window <= 0:
            why = (f"{max(window, 0):.0f} s for searches after reserving the comparison" + (f" ({tag})" if tag else "")
                   + (f"; {note}" if note else ""))
            self.search_record.update(why=why, ended=_now())
            self.event("search", "skipped", why=why)
            return [], []
        if tag:
            self.event("search", "window", why=f"{window:.0f} s for A3/A4 from the {tag} parent"
                       + (f" ({note})" if note else ""))
        dev = ctx.budget.deadline
        if dev is not None:
            ctx.budget.deadline = min(dev - reserve, time.time() + window)
        evolved, modules = [], []
        before = {role: ctx.budget.used.get(role, 0) for role in ("a3", "a4")}
        self.search_record["attempted"] = True
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f3 = pool.submit(self.a3_rounds, base, cases, refs, iterations3, window, folder=evolution_dir, tag=tag,
                                 **planned)
                if decomposable:  # plan task 12: the proposal, then (when it applies) the cut search, in A4's thread
                    f4 = pool.submit(self.a4_paths, base, cases, refs, known, research_dir, iterations4, applicable,
                                     strategy)
                else:
                    f4 = pool.submit(self.a4_cuts, base, cases, refs, known, research_dir, iterations4,
                                     **planned) if applicable else None
                for name, future in (("A3", f3), ("A4", f4)):
                    if future is None:
                        continue
                    try:
                        found = list(future.result() or [])
                    except BudgetExceeded as error:
                        found = []
                        self.search_record["failures"][name] = str(error)[:300]
                        self.event(name, "budget", why=str(error))
                    except Exception as error:
                        found = []
                        self.search_record["failures"][name] = f"{type(error).__name__}: {str(error)[:300]}"
                        self.event(name, "failed", why=f"{type(error).__name__}: {str(error)[:300]}")
                    if name == "A3":
                        evolved = found
                    else:
                        modules = found
        finally:
            ctx.budget.deadline = dev
            calls = {role: ctx.budget.used.get(role, 0) - used for role, used in before.items()}
            completed = {role: self.completed_iterations(folder, self.search_record["started"])
                         for role, folder in (("a3", evolution_dir), ("a4", research_dir))}
            ran = bool(evolved or modules or self.proposals or any(calls.values()) or any(completed.values()))
            failures = self.search_record["failures"]
            why = "; ".join(f"{role}: {message}" for role, message in failures.items())
            self.search_record.update(ran=ran, calls=calls, completed_iterations=completed, ended=_now(),
                                      why=why or (None if ran else "no worker calls, candidates or proposals recorded"),
                                      candidates={"a3": len(evolved), "a4": len(modules)})
            if decomposable:
                self.search_record["proposals"] = [{k: r.get(k) for k in ("version", "sha256", "proof")}
                                                   for r in self.proposals]
        for cand in evolved:
            self.store(cand)
        self.event("search", "done", why=f"A3 {len(evolved)} candidates, A4 {len(modules)} modules"
                   + (f" from the {tag} parent" if tag else ""))
        return evolved, modules

    def a4_paths(self, base: Candidate, cases: list[Case], refs: dict, known: dict, out_dir: Path, iterations: int,
                 cuts: bool, strategy: dict) -> list:
        """A4's thread when its decomposition path applies (plan task 12): the decomposition proposal first
        (a4.propose_decomposition, charged to A4's share; the record goes to self.proposals), then the cut search when
        that path applies too. Returns the cut modules."""
        try:
            record = self.author("a4", lambda ctx, start: a4.propose_decomposition(
                self.p, self.reviewed, start, ctx, strategy=strategy, out_dir=Path(out_dir) / "decomposition"),
                start=base, purpose="search")
        except BudgetExceeded:
            raise
        except Exception as error:  # noqa: BLE001 - a failed proposal leaves the cut search running
            record = None
            self.event("A4", "decomposition failed", why=f"{type(error).__name__}: {str(error)[:300]}")
        if record is not None:
            with self.lock:
                self.proposals.append(record)
            self.event("A4", "decomposition proposed", why=f"proposal {record['sha256'][:12]} v{record['version']} "
                       f"(proof status {record['proof']}) for {base.id}")
        if not cuts:
            return []
        return self.a4_cuts(base, cases, refs, known, out_dir, iterations, strategy=strategy)

    def a4_cuts(self, base: Candidate, cases: list[Case], refs: dict, known: dict, out_dir: Path, iterations: int,
                **planned) -> list:
        """A4's cut search: its modules, best first."""
        return list(self.author("a4", lambda ctx, start: a4.research(
            self.p, self.reviewed, start, cases, refs, known, ctx, out_dir=out_dir, iterations=iterations, **planned),
            start=base, purpose="search") or [])

    def decomposable(self, parent: Candidate | None) -> bool:
        """Plan task 12, for the budget plan: whether A4's decomposition path is expected for `parent` (its plan, or the
        track's primary plan, selects decomposition and the parent has safe edit boundaries), without recording a
        selection. A parent not built yet (None) counts when the [strategy] relaxation switch is on. False with every
        switch off."""
        if not self.strategy_on or not self.strategy.get("relaxation"):
            return False
        if parent is None:
            return True
        try:
            found = strategies.select(parent, [f for f in (self.reviewed,) if f is not None], self.strategy)
        except Exception:  # noqa: BLE001 - an estimate only
            return False
        return a4.decomposition_applicable(parent, found)

    def combinable(self, parent: Candidate | None) -> bool:
        """Plan task 13, for the budget plan: whether the hybrid variant HR is expected for `parent` (its plan, or the
        track's primary plan, selects hybrid, with [strategy] hybrid on), without recording a selection. A parent not
        built yet (None) counts when the hybrid switch is on. False with the switch off."""
        if not self.strategy_on or not self.strategy.get("hybrid"):
            return False
        if parent is None:
            return True
        try:
            found = strategies.select(parent, [f for f in (self.reviewed,) if f is not None], self.strategy)
        except Exception:  # noqa: BLE001 - an estimate only
            return False
        return hybrids.applies(found)

    def admit_decomposition(self, base: Candidate, records: list[dict], *, folder: str = "research") -> dict:
        """Plan task 12: A4's decomposition proposals (best first) through their checks, C4 and A2's integration.
        1. Bound claims: a claim resting on inexact values is removed as guidance; the others are checked on A5's tiny
           cases with proven optima (a4.check_bounds: the declared model enumerated exactly); a refuted claim is removed
           as "refuted", an unchecked one as "guidance" (fail closed). Each removal is a new version with its own digest.
        2. C4 (a5.review_decomposition, the opposite-family review binding of self.review, bound to the version's
           SHA-256): not PASS excludes the proposal (a research hypothesis). A remaining claim is "proved" only with
           A5's sound verdict, its assumptions covered and no gaps (_proof_of) on valid checks; otherwise it is removed
           as "rejected" BEFORE any variant is built, so a guidance-only variant never carries it.
        3. A2 integrates the final version (a2.integrate_decomposition, a recorded reply): the R candidate.
        Returns {"candidate", "why", "record" (the final version's file), "sha256", "proof", "review"}."""
        from fora import relaxation

        out: dict = {"candidate": None, "why": "no decomposition proposal", "record": None}
        for index, record in enumerate(records):
            name = f"{folder}/decomposition-{index + 1}"
            versions = [record]

            def revise(proposal: dict, why: str) -> None:
                versions.append(a4.revise_proposal(versions[-1], proposal, why))

            proposal = record["proposal"]
            inexact = [c["id"] for c in proposal.get("claims") or [] if c.get("status") == "guidance"]
            if inexact:
                revise(relaxation.remove_claims(proposal, "guidance", "it rests on values that are not exact subproblem "
                                                "optima: guidance only, never a bound", ids=inexact),
                       "claims resting on inexact values removed")
            checks = {"status": "none", "why": "no bound claim"}
            if versions[-1]["proposal"].get("proof") == "claimed":
                kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
                optima = {c.name: float(c.expected["objective"]) for c in kit.tiny if (c.expected or {}).get("feasible")
                          is True and isinstance((c.expected or {}).get("objective"), (int, float))}
                try:
                    checks = a4.check_bounds(versions[-1], list(kit.tiny), optima, self.ctx)
                except BudgetExceeded:
                    raise
                except Exception as error:  # noqa: BLE001 - an unchecked claim is removed, never trusted
                    checks = {"status": "unchecked", "why": f"{type(error).__name__}: {str(error)[:300]}"}
                if checks["status"] == "refuted":
                    revise(relaxation.remove_claims(versions[-1]["proposal"], "refuted", checks["why"]),
                           "claims refuted by the tiny-case checks")
                elif checks["status"] != "valid":
                    revise(relaxation.remove_claims(versions[-1]["proposal"], "guidance", "not checked on tiny cases ("
                                                    + str(checks.get("why"))[:300] + "): guidance only"),
                           "claims that could not be checked removed")
            reviewed = versions[-1]
            review = self.review("C4", a5.review_decomposition, self.p, self.kit, self.reviewed, reviewed, checks,
                                 self.ctx, subject=f"decomposition {reviewed['sha256'][:12]}", author="A4",
                                 bind={"artifact_sha256": reviewed["sha256"], "artifact": "decomposition proposal",
                                       "proposal_version": reviewed["version"], "parent": base.id,
                                       "program_sha256": reviewed.get("program_sha256")})
            proof = _proof_of(review, self.last_record)
            reviewed["review"] = self.last_record
            reviewed["review_decision"] = review.decision
            if review.decision != PASS:
                hypothesis = {"decomposition": f"{name}.json", "sha256": reviewed["sha256"],
                              "why": f"C4 {review.decision}: the proposal stays outside the solver"}
                self.st["hypotheses"].append(hypothesis)
                self.ctx.save(f"{name}.json", {"versions": versions, "admitted": False})
                self.event("A4", "decomposition excluded", why=f"{reviewed['sha256'][:12]}: C4 {review.decision}")
                out.update(why=f"decomposition proposal {reviewed['sha256'][:12]} not approved at C4 ({review.decision})")
                continue
            if reviewed["proposal"].get("proof") == "claimed":
                if proof["accepted"] and checks.get("status") == "valid":
                    proved = relaxation.mark_proved(reviewed["proposal"])
                    versions.append(a4.revise_proposal(reviewed, proved, "claims proved at C4 on valid checks"))
                else:
                    revise(relaxation.remove_claims(reviewed["proposal"], "rejected",
                                                    f"C4 did not accept the proof ({proof.get('verdict')}; gaps "
                                                    f"{proof.get('gaps')})"), "claims rejected at C4")
            final = versions[-1]
            final.setdefault("review", reviewed["review"])
            final["reviewed_sha256"] = reviewed["sha256"]
            self.ctx.save(f"{name}.json", {"versions": versions, "admitted": True, "final": final["sha256"]})
            self.event("A4", "decomposition admitted", why=f"{final['sha256'][:12]} v{final['version']} (proof "
                       f"{final['proof']}; C4 {self.last_record})")
            self.remember("mathematics", {"family": "decomposition", "argument": final["proposal"].get("argument", ""),
                                          "status": final["proof"], "conjecture": final["proof"] != "proved"})
            out.update(record=f"{name}.json", sha256=final["sha256"], proof=final["proof"], review=reviewed["review"])
            try:
                cand = self.author("a2", lambda ctx, start: a2.integrate_decomposition(
                    self.p, self.reviewed, start, final, ctx), start=base, purpose="integrate")
            except BudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001 - no integration: the variant is skipped with the reason
                out["why"] = f"A2 could not integrate the decomposition: {type(error).__name__}: {str(error)[:300]}"
                return out
            self.store(cand)
            out.update(candidate=cand, why=None)
            return out
        return out

    @staticmethod
    def decomposition_evidence(cand: Candidate, decomposition: dict | None) -> dict | None:
        """The approved proposal a candidate integrates (plan task 12): its digest, version, proof status, C4 record and
        file, for the C3 review's evidence and binding; None for any other candidate."""
        bound = (cand.metrics or {}).get("decomposition")
        if not bound or not decomposition or decomposition.get("sha256") != bound.get("sha256"):
            return None
        return {"sha256": bound["sha256"], "version": bound.get("version"), "proof": bound.get("proof"),
                "claims": bound.get("claims"), "removed": bound.get("removed"), "review": decomposition.get("review"),
                "record": decomposition.get("record")}

    @staticmethod
    def decomposition_blockers(cand: Candidate, decomposition: dict | None) -> list[str]:
        """A candidate that claims a decomposition must integrate exactly this line's approved version (plan task 12)."""
        bound = (cand.metrics or {}).get("decomposition")
        if not bound:
            return []
        if not decomposition or decomposition.get("sha256") != bound.get("sha256"):
            return ["unreviewed decomposition: the guidance is not this line's approved proposal version"]
        return []

    def compare_reserve(self, cases: list[Case]) -> float:
        """Time the progressive comparison may need: every challenger screened, the anchor and the finalists
        run in full (with the sealed set) and rerun on the variability subset, then the decisions."""
        policy = self.policy
        sealed = list(self.kit.stress) if policy.sealed and self.kit else []
        screen = selection.screen_cases(list(cases), policy)
        subset = selection.repeat_subset(list(cases), policy)
        full = self.expect([*cases, *sealed]) + policy.repeats * (self.expect(subset) if subset else 0)
        return ((1 + policy.max_challengers) * (self.expect(screen) if screen else 0)
                + (1 + policy.finalists) * full + DECISION_ALLOWANCE_S)

    def a3_rounds(self, base: Candidate, cases: list[Case], refs: dict, iterations: int, window: float, *,
                  folder: Path | None = None, tag: str = "", strategy: dict | None = None) -> list[Candidate]:
        """A3's search, then the plateau decision on its unused budget (fora.plateau): restart from the best
        program with a new seed, restart on harder TRAIN cases, or stop (spare time to selection). Every
        decision is recorded. Returns every round's candidates, the latest round first. `strategy` (plan task 10,
        enabled runs only): the selected plan, passed to every round."""
        ctx = self.ctx
        root = Path(folder) if folder is not None else ctx.run_dir / "evolution"
        planned = {"strategy": strategy} if strategy is not None else {}
        search = combined.author_policy(ctx.settings)
        if search and search.iterative_search:
            from fora import iterative
            cases = iterative.panel(cases)
            refs = {case.name: refs[case.name] for case in cases if case.name in refs}
        found = list(self.author("a3", lambda job, start: a3.evolve(
            self.p, start, self.reviewed, cases, refs, job, out_dir=root, iterations=iterations, **planned),
            start=base, purpose="search") or [])
        out, restarts, harder = root, 0, 0
        cases, refs = list(cases), dict(refs)
        while True:
            info = plateau.assess(evolve_store.read_json(out / "result.json"))
            decision = plateau.decide(info, left_s=ctx.budget.remaining_s(), window_s=window,
                                      calls_left=ctx.budget.left("a3"), restarts=restarts,
                                      max_restarts=int(selection.section(ctx.settings, "plateau").get("restarts", 2)),
                                      patience=int(self.b.get("patience", 6)), iterations=iterations,
                                      harder_possible=self.generator_code() is not None, harder_done=harder > 0)
            with self.lock:
                self.st.setdefault("search_decisions", []).append(
                    {"time": _now(), "search": "A3", "round": restarts, "folder": str(out.relative_to(ctx.run_dir)),
                     "line": tag or None,
                     "facts": {k: info[k] for k in ("status", "stop", "levels", "seed", "best", "flat", "evaluated",
                                                    "screened_out", "children", "calls")}} | decision)
            self.event("A3", f"plateau decision: {decision['action']}", why=decision["why"])
            if decision["action"] == "stop":
                if decision.get("spare"):
                    self.extra_repeats = 1
                return found
            restarts += 1
            seed = found[0] if found else base
            if decision["action"] == "harder":
                harder += 1
                try:
                    made, more = self.harder_cases(harder, base, tag=tag)
                except BudgetExceeded as error:
                    self.event("A3", "plateau decision: stop", why=f"no time for harder cases: {error}")
                    return found
                if not made:
                    self.event("A3", "plateau decision: stop", why="no harder training case could be made")
                    return found
                cases, refs = cases + made, refs | more
            out = root / f"restart-{restarts}"
            try:
                new = list(self.author("a3", lambda job, start: a3.evolve(
                    self.p, start, self.reviewed, cases, refs, job, out_dir=out, iterations=int(decision["iterations"]),
                    seed_offset=restarts, start_level=decision.get("level"), **planned), start=seed, purpose="search")
                    or [])
            except BudgetExceeded as error:
                self.event("A3", "restart stopped", why=str(error))
                return found
            known = {c.id for c in new}
            found = new + [c for c in found if c.id not in known]

    def generator_code(self) -> str | None:
        """A6's current generator (revised by the adversarial loop, else the TRAIN generator), if any."""
        for path in (self.ctx.run_dir / "cases" / "adversarial" / "generator.py",
                     self.ctx.run_dir / "cases" / "train" / "generator.py"):
            if path.is_file():
                return path.read_text()
        return None

    def harder_cases(self, k: int, base: Candidate, *, tag: str = "") -> tuple[list[Case], dict]:
        """Harder TRAIN cases from A6's generator (no model call; [plateau] harder knobs), disjoint from every
        other dataset, with the frozen baseline's objectives as their references. Search only."""
        code = self.generator_code()
        if code is None:
            return [], {}
        knobs = list(selection.section(self.ctx.settings, "plateau").get("harder") or HARDER)
        seed = int(digest(f"{self.p.slug}/{self.ctx.run_dir.name}/{tag}"), 16) % 1_000_000
        label = f"train-hard{k}" + (f"-{tag}" if tag else "")
        made, problems = instances.generate(self.p, code, self.ctx, kind=TRAIN, knobs=knobs,
                                            out_dir=self.ctx.run_dir / "cases" / label,
                                            seed=a6.SEEDS["train"] + 500_000 * k + seed, prefix=label)
        stored = self.st.get("cases") or {}
        others = [*self.p.public, *self.kit.tiny, *self.kit.regression, *self.kit.stress,
                  *[Case.from_dict(c) for kind in (TRAIN, VALIDATION) for c in stored.get(kind, [])]]
        made, dropped = _disjoint(made, others)
        made = [c for c in made if (c.expected or {}).get("feasible") is not False]
        if not made:
            self.event("A6", "harder cases failed", why="; ".join(problems[:3]) or f"dropped {dropped}")
            return [], {}
        self.need("references (harder cases)", self.estimate(made))
        if combined.author_policy(self.ctx.settings):
            from fora import team_evidence
            team_evidence.register(self, made, generator=digest(code))
        report = self.evaluate(base, made, f"reference-hard{k}")
        refs = report.objectives()
        with self.lock:
            self.st["references"] = dict(self.st.get("references") or {}) | refs
            self.st["known"] = dict(self.st.get("known") or {}) | {
                r.case: [r.solution] for r in report.results if r.ok and r.solution}
            cases = self.st.setdefault("cases", {})
            cases[TRAIN] = list(cases.get(TRAIN, [])) + [c.to_dict() for c in made]
            datasets = self.st.setdefault("datasets", {})
            datasets[label.replace("-", "_")] = _dataset("A6 generator (no model call)",
                                                  "harder A3 training cases after a flat search", made)
        self.event("A6", "harder training cases", why=f"{len(made)} case(s) {[c.name for c in made]}, "
                   f"{len(refs)} with a baseline objective" + (f"; generator problems: {problems[:2]}" if problems else ""))
        return made, refs

    def admit(self, base: Candidate, modules: list, known: dict, *, folder: str = "research"):
        """Check A4's modules (best first) with the fixed validator on small cases (every cut generated there is
        certified), then A5 reviews the general proof of every family that was not refuted (C4). Only a module whose
        every family is "proved" enters the comparison (issue 15): the validator's sample checks and per-instance
        certificates are recorded as evidence apart from the proof and never approve a family on their own. A module
        with an undeclared, refuted or incompletely checked family is rejected without review, and so is one whose
        checks were inconclusive (plan task 12: separate() raised or the validator failed before any family was
        checked); an admitted one is restricted to its families (a4.restrict: engine.compose drops any other cut at run
        time)."""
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
            for family, row in list(module.admission.items()):  # a cut left open (time) or unchecked: never reviewed
                status = row.get("status", "open") if isinstance(row, dict) else None
                if status is not None and status not in REJECTED_CHECKS and not fully_checked(row):
                    module.admission[family] = {**row, "status": "incomplete", "validator_status": status}
            statuses = {f: module.admission.get(f, {}).get("status", "open") for f in module.families}
            # Issue 15: a family the validator saw that the module did not declare (refuted or not), a refuted family
            # and an incompletely checked one each reject the module before any review.
            undeclared = {f: f"undeclared, {row.get('status', 'open')}" for f, row in module.admission.items()
                          if f not in module.families}
            if not undeclared and not set(REJECTED_CHECKS) & set(statuses.values()):
                for family, status in statuses.items():
                    if status == "proved":
                        continue
                    row = dict(module.admission.get(family, {}))
                    if status != "open":  # e.g. a per-family "certified" from an older validator: evidence only
                        row = {**row, "status": "open", "validator_status": status}
                    review = self.review("C4", a5.review_validity, self.p, self.kit, self.reviewed, family,
                                         module.arguments.get(family, ""), row, self.ctx, subject=f"family {family}",
                                         author="A4")
                    proof = _proof_of(review, self.last_record)
                    module.admission[family] = {**row, "status": "proved" if proof["accepted"] else "open",
                                                "proof": proof, "review": self.last_record}
            statuses = {f: module.admission.get(f, {}).get("status", "open") for f in module.families}
            if module.admitted():  # issue 15: at run time only the admitted families' cuts reach the model
                module = replace(module, code=a4.restrict(module.code, module.families))
            self.ctx.save(f"{folder}/module-{index + 1}.json", module.to_dict())
            if module.admitted():
                self.event("A4", "admitted", why=f"module {index + 1}: {statuses}")
                for family in module.families:
                    self.remember("mathematics", {"family": family, "argument": module.arguments.get(family, ""),
                                                  "status": statuses[family], "conjecture": False})
                return module
            hypothesis = {"module": f"{folder}/module-{index + 1}.json", "families": statuses | undeclared,
                          "why": "not every family certified or proved; kept outside the verified solver"}
            self.st["hypotheses"].append(hypothesis)
            self.event("A4", "excluded", why=f"module {index + 1}: {statuses | undeclared}")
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
                cases: list[Case], references: dict, *, decomposition: dict | None = None) -> list[dict]:
        """Head-to-head of every challenger with the anchor (the incumbent I, or the frozen baseline B when it
        is the incumbent) on identical cases, limits and repeats, progressively (fora.selection): a screen at
        reduced limits on cheap cases, then the full evaluation of the best `finalists` survivors and the anchor
        (the sealed C2 stress set joins as a feasibility gate) with reruns of a variability subset. B (when it
        is not the anchor), every A3 candidate (H, H2, ...), C and HC challenge; skipped, screened-out and
        out-of-time variants keep their reason. Plan task 12: `decomposition` (admit_decomposition) adds R, the frozen
        baseline with A4's approved decomposition integrated by A2."""
        policy, direction = self.policy, self.p.direction
        # issue 08: the registry token this comparison saw before it ran anything (shared runs), advanced only by its
        # own suspension of the anchor; its winner is published against it (promote: pinned_token), never a later one
        self.compared_token = (registry.view(self.ctx.settings, self.key)["token"], None) if self.shared else None
        anchor_name = "I" if incumbent.id != base.id else "B"
        variants: list[tuple[str, Candidate | None, str | None]] = [(anchor_name, incumbent, None)]
        if anchor_name == "I":
            variants.append(("B", base, None))
        hs = list(evolved)[:policy.max_challengers]
        h = hs[0] if hs else None
        variants.append(("H", h, None if h else "A3 found no candidate better than the baseline on training"))
        variants += [(f"H{k + 2}", cand, None) for k, cand in enumerate(hs[1:])]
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
        if decomposition is not None:
            variants.append(("R", decomposition.get("candidate"), None if decomposition.get("candidate")
                             else decomposition.get("why")))
        self.decomposition = decomposition
        sealed_cases = list(self.kit.stress) if policy.sealed and self.kit else []
        sealed = {c.name for c in sealed_cases}
        full_cases = [*cases, *sealed_cases]
        known_feasible = set(references) | {c.name for c in cases if c.kind == REGRESSION and
                                            (c.expected or {}).get("feasible") is not False} \
            | {c.name for c in full_cases if c.kind in (TINY, STRESS) and (c.expected or {}).get("feasible") is True}
        rows, contenders = [], {}
        for name, cand, skipped in variants:
            if cand is None:
                rows.append({"variant": name, "candidate": None, "skipped": skipped})
                self.event("compare", f"{name} skipped", why=skipped)
                continue
            if any(c.id == cand.id for c in contenders.values()):
                rows.append({"variant": name, "candidate": cand.id, "skipped": "same solver as another variant"})
                continue
            contenders[name] = cand
            rows.append({"variant": name, "candidate": cand.id, "origin": cand.origin, "skipped": None, "_cand": cand})
        challengers = [n for n in contenders if n != anchor_name]
        if not challengers:  # nothing to compare: the anchor's runs would decide nothing
            self.reports, self.selection, self.module, self.profiles = {}, list(cases), module, {}
            self.anchor = None
            self.comparison = {"time": _now(), "anchor": anchor_name, "rows": rows, "references": references,
                               "threshold": policy.threshold, "per_case": {},
                               "note": "no challenger reached the comparison; the incumbent was not rerun"}
            self.save_comparison()
            return rows
        # Stage 1: screen on cheap cases at reduced limits.
        screens: dict[str, dict] = {}
        finalists = list(challengers)
        cheap = selection.screen_cases(list(cases), policy) if challengers else []
        if cheap:
            self.need("screen", self.expect(cheap) * (1 + len(challengers)))
            anchor_screen = self.evaluate(contenders[anchor_name], cheap, "screen")
            for name in challengers:
                report = self.evaluate(contenders[name], cheap, "screen")
                screens[name] = selection.screen_verdict(report, anchor_screen, cheap, known_feasible=known_feasible,
                                                         direction=direction, policy=policy)
            passed = sorted((n for n in challengers if screens[n]["passed"]), key=lambda n: -screens[n]["mean"])
            finalists = passed[:policy.finalists]
            for name in passed[policy.finalists:]:
                screens[name] = screens[name] | {"passed": False, "why": (
                    f"screen passed (paired score {screens[name]['mean']:.4f}) but {policy.finalists} better-screened "
                    "challenger(s) took the full evaluation")}
            self.event("compare", "screen", why="; ".join(f"{n}: {screens[n]['why']}" for n in challengers)[:900])
        # Stage 2: the final comparison (fora.selection.head_to_head): the anchor and the finalists on the same
        # cases, limits, repeat schedule and seeds, order alternating; scored on the validation groups only.
        anchor_sha = self.sha_of(contenders[anchor_name])
        suspended = registry.view(self.ctx.settings, self.key)["suspended"]
        plan = selection.plan(full_cases, policy)
        subset = plan["repeat"]
        repeats = (policy.repeats + self.extra_repeats) if subset else 0
        names = [anchor_name]
        if not plan["hold"]:
            cost = self.expect(full_cases) + repeats * self.expect(subset)
            self.need(f"compare {anchor_name}", cost)
            for name in finalists:
                try:
                    self.need(f"compare {name}", (1 + len(names)) * cost)
                except BudgetExceeded as error:
                    screens[name] = (screens.get(name) or {}) | {"passed": False, "why": f"no time for the full run: {error}"}
                    continue
                names.append(name)
        extra = {}
        for name in names:
            cand = contenders[name]
            if cand.strengthening and (module is None or cand.strengthening.strip() != module.code.strip()
                                       or not module.admitted()):
                extra[name] = ["invalid or unverified cuts: the strengthening differs from the admitted module"]
            if self.decomposition_blockers(cand, decomposition):
                extra[name] = extra.get(name, []) + self.decomposition_blockers(cand, decomposition)
        if anchor_sha in suspended:  # it never competes again; the no-incumbent rule applies to the others
            extra[anchor_name] = [f"suspended in the registry: {suspended[anchor_sha].get('why')}"]
        decision = selection.head_to_head(
            names, full_cases, lambda n, batch, label, seed: self.evaluate(contenders[n], batch, label, seed=seed),
            incumbent=None if anchor_sha in suspended else anchor_name, direction=direction, policy=policy,
            known_feasible=known_feasible, sealed=sealed, seeded={n: selection.takes_seed(contenders[n].solver) for n in names},
            extra_blockers=extra, rounds=repeats)
        self.decision = decision
        if decision["suspend"]:
            failing = [c for c in full_cases if c.name in decision["incumbent_failures"]]
            self.suspend_hash(anchor_sha, f"confirmed feasibility failure in the comparison on "
                              f"{selection.alias(decision['incumbent_failures'], sealed)}", witnesses=failing,
                              candidate=contenders[anchor_name].id)
            if self.compared_token is not None:  # its own suspension, recognised under the key's lock
                self.compared_token = own_update_token(self.ctx.settings, self.key, self.compared_token[0],
                                                       actor=self.actor, sha=anchor_sha)
        runs = decision["runs"]
        reports = {name: rep[0] for name, rep in runs.items()}
        self.reports, self.selection, self.module = reports, list(cases), module
        self.profiles = dict(decision["profiles"])
        for row in rows:
            name = row["variant"]
            if row["skipped"]:
                continue
            if name not in runs:
                screen = screens.get(name) or {}
                why = decision["why"] if plan["hold"] and name in finalists else screen.get("why", "not evaluated")
                row.update(stage="screen" if not plan["hold"] or name not in finalists else "held", screen=screen,
                           eligible=False, blockers=list(screen.get("blockers") or []) or [why])
                continue
            prof = decision["profiles"][name]
            blockers = list(decision["blockers"].get(name) or [])
            cand = row["_cand"]
            validation = [r for r in reports[name].results if r.kind in (VALIDATION, ADV_VALIDATION)]
            row.update({
                "stage": "full", "screen": screens.get(name),
                "quality": prof["Q"], "mean": prof["Q"], "Q": prof["Q"], "V": prof["V"], "A": prof["A"],
                "worst": prof["worst"], "margin": prof["margin"], "noise": prof["noise"],
                "spread": prof["spread"], "time_share": prof["time_share"], "peak_mb": prof["peak_mb"],
                "failures": prof["failures"], "timeouts": prof["timeouts"], "unmeasured": prof["unmeasured"],
                "validation": {"ok": sum(r.ok for r in validation), "total": len(validation),
                               "quality": prof["Q"] if validation else None},
                "runs": len(runs[name]), "seeded": selection.takes_seed(cand.solver),
                "blockers": blockers, "eligible": not blockers})
        anchor_source = engine.compose(contenders[anchor_name].solver, contenders[anchor_name].strengthening)
        self.anchor = (anchor_name, contenders[anchor_name].id, releases.sha256(anchor_source))
        public_rows = {k: [r.to_dict() for r in v.results if r.case not in sealed] for k, v in reports.items()}
        self.comparison = {"time": _now(), "anchor": anchor_name,
                           "cases": [{"name": c.name, "kind": c.kind, "class": selection.case_class(c),
                                      "weight": policy.weight(c), "limit": c.time_limit} for c in cases],
                           "sealed_cases": len(sealed_cases),
                           "screen_cases": [{"name": c.name, "limit": c.time_limit} for c in cheap],
                           "repeat_cases": selection.alias([c.name for c in subset], sealed), "repeats": repeats,
                           "policy": policy.record(), "outcome": decision["outcome"],
                           "decision_why": decision["why"],
                           "plan": {"scored": selection.alias(plan["scored"], sealed), "counts": plan["counts"],
                                    "excluded": {k: v for k, v in plan["excluded"].items() if k not in sealed},
                                    "references": {k: v for k, v in plan["references"].items() if k not in sealed},
                                    "hold": plan["hold"]},
                           "measurement": decision["measurement"] | {"incomplete": len(decision["measurement"].get("incomplete") or [])},
                           "baseline_objectives": references, "threshold": policy.min_gain, "rows": rows,
                           "per_case": public_rows, "report": decision.get("report")}
        if sealed:
            self.ctx.save("a5_private/comparison-sealed.json", {k: [r.to_dict() for r in v.results if r.case in sealed]
                                                                 for k, v in reports.items()})
        self.record_decision(decision, kind="promotion",
                             contenders={n: self.sha_of(contenders[n]) for n in names},
                             incumbent=anchor_name if anchor_sha not in suspended else None, cases=full_cases,
                             extra={"run": f"{self.p.slug}/{self.ctx.run_dir.name}",
                                    "variants": {n: contenders[n].id for n in names}})
        self.save_comparison()
        return rows

    def save_comparison(self) -> None:
        clean = dict(self.comparison)
        clean["rows"] = [{k: v for k, v in row.items() if not k.startswith("_")} for row in self.comparison["rows"]]
        self.ctx.save("comparison.json", clean)
        self.st["comparison"] = "comparison.json"
        self.save()

    def choose(self, rows: list[dict], incumbent: Candidate, references: dict) -> Candidate | None:
        """The final comparison's decision (fora.selection.head_to_head): feasibility gates first; against an
        eligible incumbent, the ordinary and combined gains above max(min_gain, noise) and no scored case
        dropping more than worst_drop; without one (suspended), the best contender passing every gate, with no
        improvement claimed. Qualifying challengers in the decision's ranking (Q, worst case, runtime margin);
        the proposed winner needs A5's PASS (C3; C4 when it carries an A4 module), otherwise the next one is
        reviewed, and without one the incumbent stays (or the problem is unresolved). Every decision is recorded."""
        policy = self.policy
        anchor = next(r for r in rows if r["variant"] == self.comparison.get("anchor", "B"))
        decision = self.decision or {}
        outcome = decision.get("outcome")
        verdicts = decision.get("rows") or {}
        decisions, accepted = [], []

        def reject(row: dict, why: str) -> None:
            decisions.append({"variant": row["variant"], "candidate": row["candidate"], "decision": "rejected", "why": why})
            self.event("select", "rejected", variant=row["variant"], candidate=row["candidate"], why=why)
            self.remember("experiments", {"event": "selection", "candidate": row["candidate"], "variant": row["variant"],
                                          "origin": row.get("origin"), "parent": incumbent.id,
                                          "quality": row.get("quality"), "decision": "rejected", "reason": why})

        for row in rows:
            if row["variant"] == anchor["variant"] or row["skipped"]:
                continue
            if row.get("stage") == "screen":
                reject(row, (row.get("screen") or {}).get("why") or "; ".join(row.get("blockers") or []))
                continue
            if outcome == selection.HOLD or row["variant"] not in verdicts:
                reject(row, decision.get("why") or "; ".join(row.get("blockers") or []) or "not evaluated")
                continue
            verdict = verdicts[row["variant"]]
            row.update(gain=verdict.get("gain"), required_gain=verdict.get("required"), noise=verdict.get("noise"),
                       judgement=verdict["why"])
            if verdict["accept"]:
                accepted.append(row)
            else:
                reject(row, verdict["why"])
        ranking = list(decision.get("ranking") or [])
        accepted.sort(key=lambda r: ranking.index(r["variant"]) if r["variant"] in ranking else len(ranking))
        winner = None
        for row in accepted:
            cand = row["_cand"]
            checkpoint = "C4" if cand.strengthening else "C3"
            evidence = {"candidate": self.reports[row["variant"]].to_dict(),
                        "incumbent": self.reports[anchor["variant"]].to_dict(),
                        "table": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
                        "references": (decision.get("plan") or {}).get("references"), "proposed": row["variant"],
                        "threshold": policy.min_gain, "outcome": outcome,
                        "incumbent_id": incumbent.id, "judgement": row["judgement"],
                        "admission": self.module.admission if cand.strengthening and self.module else None}
            bound = self.decomposition_evidence(cand, getattr(self, "decomposition", None))
            if bound:
                evidence["decomposition"] = bound
            try:
                review = self.review(checkpoint, a5.review_candidate, self.p, self.kit, incumbent, cand, evidence,
                                     self.ctx, checkpoint=checkpoint, formulation=self.reviewed, cases=self.selection,
                                     subject=cand.id, author=cand.origin, artifact=cand, **({"bind": {
                                         "proposal_sha256": bound["sha256"], "proposal_review": bound["review"]}}
                                         if bound else {}))
            except BudgetExceeded as error:
                decisions.append({"variant": row["variant"], "candidate": cand.id, "decision": "unreviewed",
                                  "why": f"no review within budget: {error}"})
                self.event("select", "unreviewed", variant=row["variant"], why=str(error))
                break
            if review.decision == PASS:
                why = f"{row['variant']} {row['judgement']}; A5 {checkpoint} PASS"
                decisions.append({"variant": row["variant"], "candidate": cand.id, "decision": "promoted", "why": why})
                winner = cand
                winner.metrics = dict(winner.metrics) | {"selection": {k: row.get(k) for k in (
                    "quality", "Q", "V", "A", "gain", "required_gain", "worst", "margin", "noise", "failures",
                    "timeouts", "peak_mb", "time_share", "validation", "runs")} | {
                    "anchor": anchor["variant"], "anchor_id": anchor["candidate"], "outcome": outcome}}
                self.remember("experiments", {"event": "selection", "candidate": cand.id, "variant": row["variant"],
                                              "origin": cand.origin, "parent": incumbent.id, "quality": row["quality"],
                                              "decision": "promoted", "reason": why})
                self.winner_why = why
                break
            reject(row, f"A5 {checkpoint} {review.decision}: " + "; ".join(f.observation[:160] for f in review.findings[:3]))
        decided = {d["variant"] for d in decisions}
        for row in accepted:  # eligible, but ranked below the winner (or after a review ran out of budget)
            if row["variant"] not in decided:
                why = (f"eligible ({row['judgement']}) but ranked below {decisions[-1]['variant']}"
                       if winner else f"eligible ({row['judgement']}) but not reviewed")
                decisions.append({"variant": row["variant"], "candidate": row["candidate"], "decision": "not chosen",
                                  "why": why})
                self.event("select", "not chosen", variant=row["variant"], candidate=row["candidate"], why=why)
        self.comparison["decisions"] = decisions
        self.comparison["winner"] = winner.id if winner else None
        if winner:
            self.comparison["why"] = self.winner_why
        elif outcome == selection.HOLD:
            self.comparison["why"] = f"incumbent kept: decision held ({decision.get('why')})"
        elif outcome in (selection.UNRESOLVED, selection.FALLBACK) or (outcome == selection.FIRST and not winner):
            self.comparison["why"] = f"no eligible solver: {decision.get('why')}"
            for row in rows:  # every contender of the comparison is a fallback contender (decision 3)
                if row.get("_cand") is not None and not row.get("skipped"):
                    self.note_candidate(row["_cand"], f"comparison {row['variant']}")
        else:
            self.comparison["why"] = "incumbent kept: no eligible candidate with a reviewed gain"
        self.save_comparison()
        self.event("select", "winner" if winner else "incumbent kept", why=self.comparison["why"])
        if not winner and outcome in (selection.UNRESOLVED, selection.FIRST, selection.FALLBACK):
            self.fallback(self.comparison["why"])  # an earlier eligible version; else the chain at the phase's end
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
        compared, pinned = self.compared_token, self.pinned_token
        if compared is not None and compared[0] is None:  # issue 08: another writer changed the registry during the
            why = "the registry changed during the comparison: a new comparison is required on fresh evidence"
            self.comparison_required("publication", compared[1]["before"], compared[1], sha=self.sha_of(winner),
                                     candidate=winner.id, why=why)  # comparison, beside its own suspension: held
            self.revert(previous, why)
            return
        if compared is not None:  # issue 08: C5 publishes only against the comparison's token
            self.pinned_token = compared[0]
        try:
            record = self.release(grace=False)
        finally:
            self.pinned_token = pinned
        if not record["passed"] and not record.get("deferred"):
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
        if self.paired_mode and not self.ctx.settings.run.get("paired_final"):  # C5: only the paired run's one winner
            if not inc.get("deferred"):
                inc["deferred"] = True
                self.event("C5", "deferred", why=f"{inc['id']}: a paired run's C5 verifies only the one winner of the "
                           "common comparison, after both tracks close")
                self.save()
            return {"passed": False, "deferred": True, "outcome": "deferred", "candidate": inc["id"],  # never "passed":
                    "why": "C5 deferred to the paired run's single winner"}  # nothing was verified (plan task 8)
        self.release_deadline(grace=grace)
        try:
            return self._release(inc)
        finally:
            self.dev_deadline()

    def _release(self, inc: dict) -> dict:
        ctx, p = self.ctx, self.p
        cand = self.candidate(inc)
        source = self.exact.get(cand.id) or engine.compose(cand.solver, cand.strengthening)  # frozen exact bytes
        sha = hashlib.sha256(source.encode()).hexdigest()
        attempt = len(self.st["releases"]) + 1
        folder = Path("release") / "attempts" / str(attempt)
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        # C5 verifies this single frozen candidate. A confirmed failure BLOCKS it (gate); incomplete verification
        # (no valid final suite, Docker unavailable, a test the checker cannot judge, an unmeasured public case, an
        # A5 HOLD) HOLDS it (hold). Either way the incumbent stays; C5 never reorders or ranks other candidates.
        gate: list[str] = []
        hold: list[str] = []
        # task 6 (issue 08): a release without a comparison token publishes only against the token read now, before C5
        # ran anything (publish); it is never reread afterwards
        self.release_token = registry.view(ctx.settings, self.key)["token"] if self.shared else None
        # ONE immutable list of required regressions (issue 07): the registry's suite and every kit's cases (both
        # tracks' in a paired run), deduplicated by content, unique ids; the same list runs natively, in Docker and
        # in a rollback's recheck. Required evidence that is unavailable holds the release.
        required, required_record = self.required_set()
        self.required, self.required_record = required, required_record
        if required_record["problems"]:
            hold.append("required regression evidence unavailable: " + "; ".join(required_record["problems"])[:600])
        final = self.final_stress(kit, attempt, candidate=sha)  # fresh and sealed, bound to this candidate
        if self.final_problem:
            hold.append(self.final_problem)
        requested = [*p.public, *final, *required]
        native = engine.evaluate(source, requested, slug=p.slug, python=ctx.python,
                                 checker=self.checker, workers=ctx.workers, keep=ctx.run_dir / folder / "native")
        ctx.save(str(folder / "native.json"), native.to_dict())
        if not _replay_matches(requested, native):
            hold.append("native replay incomplete: results do not match the requested cases and limits")
        self.exposed(final, native, label=f"C5-{attempt}-native", candidate=cand.id)
        public_failed = [r for r in native.of(PUBLIC) if not r.ok and r.measured and r.status != CHECKER_ERROR]
        if public_failed:
            gate.append("public case failed natively: " + Report(public_failed).summary()[:400])
        elif not native.all_ok(PUBLIC):
            hold.append("public case not measured (the host slept through every attempt, or the published checker "
                        "could not judge it): " + Report(native.of(PUBLIC)).summary()[:400])
        unjudged = [r for r in native.results if r.status == CHECKER_ERROR and r.kind != PUBLIC]
        if unjudged:
            hold.append(f"the published checker could not judge {len(unjudged)} answer(s) natively: a defective test "
                        "(a missing measurement), not a solver failure")
        blocked = self.blocking_failures(native, cases=required)
        if blocked:
            gate.append(f"blocking regression cases failed for feasibility: {blocked}")
        docker, docker_info = None, {"status": "off"}
        if ctx.settings.run.get("docker", False):
            try:
                ready = docker_gate.available(ctx.settings.root)
            except Exception as error:
                ready = False
                docker_info = {"status": "unavailable", "message": f"{type(error).__name__}: {error}"}
            if ready:
                try:  # every public case, the whole final suite and every required regression case, in the image
                    replayed = docker_gate.c5_cases(p.public, final, required, native,
                                                    final_cap=ctx.settings.run.get("docker_stress", "all"),
                                                    regression_cap=ctx.settings.run.get("docker_regressions", "all"),
                                                    features=self.feature_counts())
                    docker = docker_gate.replay(p, source, replayed, root=ctx.settings.root,
                                                keep=ctx.run_dir / folder / "docker", log=ctx.log)
                    docker = docker_gate.recheck(docker, replayed, python=ctx.python, checker=self.checker)
                    if not _replay_matches(replayed, docker):
                        raise docker_gate.GateError("results do not match the requested Docker cases and limits")
                    self.exposed(final, docker, label=f"C5-{attempt}-docker", candidate=cand.id)
                    status, problems, stress = docker_gate.verdict(
                        docker, advisory={c.name for c in replayed if feasibility.advisory(c)})
                    docker_info = {"status": status, "summary": self.visible(docker).summary()[:2000], "stress": stress,
                                   "replayed": {"public": sum(c.kind == PUBLIC for c in replayed),
                                                "final": sum(c.kind == STRESS for c in replayed),
                                                "regression": sum(c.kind == REGRESSION for c in replayed)}}
                    gate += [f"Docker replay failed: {problem}" for problem in problems]
                    if status == "incomplete":
                        hold.append(f"Docker replay incomplete: the published checker could not judge "
                                    f"{stress.get('unjudged')} answer(s) (a defective test, not a solver failure)")
                except Exception as error:
                    docker_info = {"status": "error", "message": f"{type(error).__name__}: {str(error)[:500]}"}
                    hold.append(f"Docker replay could not run: {docker_info['message']}")
            elif docker_info["status"] == "off":
                docker_info = {"status": "unavailable", "message": "Docker or the official images are not available"}
            if docker_info["status"] == "unavailable":
                hold.append(f"C5 could not run in the target Docker image: {docker_info.get('message', '')[:200]}")
        ctx.save(str(folder / "docker.json"), docker_info | ({"report": docker.to_dict()} if docker else {}))
        # the required list rehashed at execution (fora.required.verify): after the native run and the Docker replay,
        # an input, witness, expectation or limit that changed since it was frozen, or a case that never ran, holds C5
        drifted = required_list.verify(required, required_record, ran=native)
        if drifted:
            hold.append("required regression evidence changed or did not run: " + "; ".join(drifted)[:600])
        deps = self.dependencies(source)
        if deps.get("problem"):
            gate.append(deps["problem"])
        checks_record = None
        try:
            review = self.review("C5", a5.review_release, p, kit, cand, native, docker, ctx, cases=[*final, *required],
                                 subject=cand.id, author=cand.origin, artifact=cand, authors=self.author_models,
                                 bind={"required_regressions": required_record.get("digest")})
            checks_record = self.last_record
        except BudgetExceeded as error:
            review = Review("C5", HOLD, cand.id, findings=[Finding(f"No release review within budget: {error}", "A5",
                                                                    confirmed=False)])
        if review.decision == HOLD and not gate:
            hold.append("A5's release review is HOLD: " + "; ".join(f.observation[:160] for f in review.findings[:2]))
        # Issue 01: the deterministic checks are not an approval. Only when they pass, the independent reviewer (this
        # context's A5: the model opposite the authors in a track or a paired run) is asked to approve THESE bytes,
        # bound to their hash, parent, authors, environment and replay evidence (its own record, C5A).
        approval, approval_record, labelled = None, None, {}
        if review.decision == PASS and not gate and not hold:
            approval, approval_record = self.approve(cand, source, sha, review, folder=folder, final_id=(
                (final[0].expected or {}).get("suite_id") if final else None), docker_info=docker_info,
                checks_record=checks_record)
            labelled = self.approval_label(approval_record)  # issue 23: its review status, in every run mode
            if approval.decision != PASS:
                hold.append(f"the independent release approval is {approval.decision}: "
                            + "; ".join(f.observation[:200] for f in approval.findings[-2:]))
            elif labelled["review_status"] != INDEPENDENT:  # [release] independent_review = "label": a labelled
                # release, never in place of an independently verified incumbent (issue 23)
                current = registry.view(ctx.settings, self.key)["incumbent"] if self.shared else None
                status, why_not = labelled["review_status"], labelled.get("not_independent")
                if current and release_review_status(ctx.settings, self.key, current) == INDEPENDENT:
                    hold.append(f"the release approval is {status}, not independent ({why_not}): it never replaces "
                                + (f"the independently verified incumbent {current[:12]}" if current != sha else
                                   "the independent approval of these same bytes (plan task 8: a weaker approval never "
                                   "silently downgrades an independent release)")
                                + "; a paired run (--paired) is needed")
                else:
                    self.event("C5", "not independently verified", why=f"{cand.id}: the release approval is {status} "
                               f"({why_not}); labelled so in state.json, the registry record and every manifest "
                               "(production comparisons use --paired)")
        passed = review.decision == PASS and not gate and not hold
        outcome = "pass" if passed else ("block" if gate or review.decision == REVISE else "hold")
        # The decision is closed: the final suite retires (one decision), then its failures are disclosed.
        final_id = (final[0].expected or {}).get("suite_id") if final else None
        if final_id:
            try:
                self.suite_store.retire(final_id, by=f"C5:{self.run_key}:{attempt}:{cand.id}", why=outcome)
            except Exception as error:  # noqa: BLE001
                ctx.log(f"suites: retiring {final_id} failed: {error}")
        disclosed = [n for n in (review.evidence.get("disclosed") or []) if isinstance(n, str)]
        if disclosed and final:
            self.disclose(disclosed, pool=final)  # failed final-set cases become regression cases for the repair
            if final_id:
                self.suite_store.disclose(final_id, disclosed)

        def counts(rows: list) -> dict:
            return {"ok": sum(r.ok for r in rows), "total": len(rows)}

        record = {
            "attempt": attempt, "time": _now(), "phase": self.st.get("phase"), "candidate": cand.id,
            "origin": cand.origin, "method": cand.method, "parent": cand.parent,
            "sha256": hashlib.sha256(source.encode()).hexdigest(), "passed": passed,
            "formulation_version": self.reviewed.version if self.reviewed else None,
            "selected_because": inc.get("why"), "models": {r: self._models(r) for r in ("a1", "a2", "a3", "a4", "a5")},
            "review": review.decision, "review_record": checks_record or self.last_record,
            "approval": {"decision": approval.decision if approval else None, "record": approval_record,
                         "requested": approval is not None, "review_status": labelled.get("review_status"),
                         "independent": labelled.get("independent")},  # issue 23
            "required_regressions": {k: required_record.get(k) for k in ("digest", "count", "problems", "cases", "seal",
                                                                       "version")},
            "outcome": outcome, "hold": hold,
            "gate": gate, "public": {r.case: (r.objective if r.ok else r.status) for r in native.of(PUBLIC)},
            "public_seconds": {r.case: r.seconds for r in native.of(PUBLIC)},
            "stress": counts(native.of(STRESS)), "regression": counts(native.of(REGRESSION)),
            "final_stress": {"cases": len(final), "witnessed": sum(1 for c in final if (c.expected or {}).get("feasible")),
                             "suite": final_id},
            "docker": {"status": docker_info["status"], **({"stress": docker_info["stress"]} if "stress" in docker_info else {})},
            "dependencies": deps,
            "why": "PASS" if passed else "; ".join(gate + hold + [f"A5 {review.decision}: " + "; ".join(
                f.observation[:160] for f in review.findings[:3])])[:1000],
        }
        if passed:  # C5 passed: the ledger decides whether it replaces the published version
            record.update(self.publish(cand, source, record, folder=folder, final=final, native=native))
            passed, gate = record["passed"], list(record["gate"])
        self.st["releases"].append({k: record.get(k) for k in ("attempt", "time", "phase", "candidate", "origin",
                                                               "passed", "outcome", "hold", "review", "approval", "gate",
                                                               "docker", "why", "published", "version", "kept",
                                                               "qualification")})
        if passed:
            target = ctx.settings.algorithms_dir / p.slug / "solve.py"
            (ctx.run_dir / "release").mkdir(parents=True, exist_ok=True)
            (ctx.run_dir / "release" / "solve.py").write_bytes(source.encode())
            ctx.save("release/release.json", record | {"algorithm": str(target)})
            ctx.save("release/docker.json", docker_info | ({"report": docker.to_dict()} if docker else {}))
            inc["released"] = True
            inc["published"] = bool(record.get("published"))
            inc["version"] = record.get("version")
            self.st["release"] = record
            if record.get("published"):
                self.event("C5", "released", why=f"{cand.id} ({cand.origin}) -> {target} as {record['version']}")
            elif record.get("registry_changed"):
                self.event("C5", "publication held", why=f"{cand.id} ({cand.origin}) passed C5; not published: "
                           f"{record.get('why_kept', '')[:400]}")
            elif (record.get("qualification") or {}).get("qualified") is False:
                inc["qualified"] = False  # a C5-verified first release without qualification: never eligible
                self.event("C5", "first release not qualified", why=f"{cand.id} ({cand.origin}) passed C5 but is not "
                           f"eligible: {record.get('why_kept', '')[:300]}; the guaranteed chain designates a flagged "
                           "fallback")
            else:
                self.event("C5", "verified, kept out", why=f"{cand.id} ({cand.origin}) verified as {record.get('version')}; "
                           f"{record.get('kept')} stays published: {record.get('why_kept', '')[:300]}")
            self.remember("experiments", {"event": "release", "candidate": cand.id, "origin": cand.origin,
                                          "decision": "released" if record.get("published") else "kept out",
                                          "reason": "C5 PASS" + ("" if record.get("published") else
                                                                 f"; {record.get('why_kept', '')[:200]}"),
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
                                               decision=PASS if passed else REVISE if outcome == "block" else HOLD),
                         "report_obj": self.visible(Report(native.results + (docker.results if docker else [])))}

    def approve(self, cand: Candidate, source: str, sha: str, checks: Review, *, folder: Path, final_id: str | None,
                docker_info: dict, checks_record: str | None) -> tuple[Review, str | None]:
        """C5's second step (issue 01): ask the independent reviewer to approve these exact bytes (a5.approve_release,
        role a5:release, this context's A5: in a track or a paired run the model opposite the authors), bound to the
        full SHA-256, the parent, the authors (recovered when they worked elsewhere: self.author_models), the
        environment and the replay evidence (digests of the native and Docker reports, the final suite, the required
        regression list, the checks' record). A missing or unbound approval is HOLD; a non-independent one is HOLD in a
        paired run or with [release] independent_review = "require", else labelled by its review_status (issue 23). A
        combined run's approval is of the whole program: one too large to be shown whole is HOLD."""
        run = self.ctx.run_dir
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        environment = {"key_id": registry.key_id(self.key), **{k: self.key.get(k) for k in ("spec", "checker", "env")}}
        replay = {"native": _sha_file(run / folder / "native.json"), "docker": _sha_file(run / folder / "docker.json"),
                  "docker_status": docker_info.get("status"), "final_suite": final_id,
                  "required_regressions": self.required_record.get("digest"), "checks_record": checks_record}
        if self.accepted is not None:  # a combined run's finalist, perhaps written by both models
            return changes.approve_mixed(self, cand, source, sha, checks, environment=environment, replay=replay,
                                         checks_record=checks_record)
        whole = {"code_chars": changes.FINAL_CHARS} if combined.enabled(self.ctx.settings) else {}
        if whole and len(source) > changes.FINAL_CHARS:
            return Review(a5.APPROVAL, HOLD, cand.id, findings=[Finding(
                f"The program ({len(source)} characters) is too large to be shown whole to a reviewer", "A5")]), None
        try:
            review = self.review(a5.APPROVAL, a5.approve_release, self.p, kit, cand, checks, self.ctx, sha256=sha,
                                 source=source, parent=cand.parent, author_role=cand.origin,
                                 author_models=self.author_models, environment=environment, replay=replay,
                                 subject=cand.id, author=cand.origin, artifact=cand, authors=self.author_models,
                                 bind={"environment": environment, "replay": replay, "checks_record": checks_record},
                                 **whole)
        except BudgetExceeded as error:
            review = Review(a5.APPROVAL, HOLD, cand.id, findings=[Finding(
                f"No independent release approval within budget: {error}", "A5", confirmed=False)])
            return review, None
        return review, self.last_record

    def approval_label(self, record: str | None) -> dict:
        """Issue 23: the review status of a release approval as its binding recorded it (review_status, independent,
        not_independent); "unverified" when there is no binding."""
        binding = {}
        if record:
            path = self.ctx.run_dir / str(record)
            try:
                binding = json.loads(path.with_name(path.stem + ".binding.json").read_text())
            except (OSError, ValueError):
                binding = {}
        return {"review_status": binding.get("review_status") or UNVERIFIED,
                "independent": binding.get("independent") is True, "not_independent": binding.get("not_independent")}

    # ----------------------------------------------------------------- first releases and provenance (issues 10, 17)

    def run_mode(self) -> str:
        """How the version under release was produced: "paired" (a paired run's tracks and finalize), "tracks" (the
        two-track mode's cross step or a track), else "single". A historical re-release keeps its original mode in
        its provenance and records the mode of the comparison that re-released it here."""
        if (self.ctx.settings.run or {}).get("paired"):
            return "paired"
        if self.st.get("phase") == "cross" or self.track:
            return "tracks"
        return "single"

    def generated_in(self, cand: Candidate | None = None) -> tuple[str, dict]:
        """(run key, code revision with its "phase") of the run and PHASE that generated `cand` (default: the
        incumbent): this run, or the track named by the incumbent entry when this is a step without development of its
        own (a paired finalize, the cross step). Issue 17: the phase is the one that first recorded the candidate
        (state "born", written by entry()), so a solver made after a revision change between the baseline and a later
        phase carries that phase's revision, never the baseline's. A state written before "born" is read by time: the
        latest phase that began before the candidate's earliest entry; failing that, the first phase recorded."""
        inc = self.st.get("incumbent") or {}
        run, state = self.ctx.run_dir, self.st
        if inc.get("track"):
            sibling = self.ctx.run_dir.parent / str(inc["track"])
            if (sibling / STATE).is_file():
                run, state = sibling, load_state(sibling)
        code = state.get("code") or {}
        cid = cand.id if cand is not None else inc.get("id")
        born = ((state.get("born") or {}).get(cid) or {}) if cid else {}
        phase = born.get("phase")
        if born.get("code"):  # the revision captured with the candidate when it was first recorded
            code = dict(code) | {phase: born["code"]}
        if phase not in code and cid:
            entries = [*(state.get("candidates") or []), *(state.get("verified") or []), state.get("baseline"),
                       state.get("incumbent")]
            seen = [float(e["time"]) for e in entries if isinstance(e, dict) and e.get("id") == cid
                    and isinstance(e.get("time"), (int, float))]
            began = [(float(c.get("time") or 0.0), p) for p, c in code.items()
                     if isinstance(c, dict) and seen and float(c.get("time") or 0.0) <= min(seen)]
            phase = max(began)[1] if began else None
        if phase not in code:
            phase = next((p for p in ("baseline", "improve", "rescue") if code.get(p)), None) or next(iter(code), None)
        try:
            key = str(run.resolve().relative_to(Path(self.ctx.settings.runs_dir).resolve()))
        except (ValueError, OSError):
            key = run.name
        return key, dict(code.get(phase) or {}) | {"phase": phase}

    def provenance(self, cand: Candidate) -> dict:
        """The version's provenance for the registry record and every manifest that carries it (issue 17): the
        generating commit and run (never inferred from a branch name), the run mode, the comparison-protocol digest,
        the review identities bound to it in this run, and (set by publish) its qualification. Bytes generated in
        another run (a historical version) keep their original provenance under "original"."""
        run_key, code = self.generated_in(cand)
        now = code_revision(self.ctx.settings.root)
        frozen = None  # a paired run judges by the protocol frozen at launch (fora.paired protocol.json, issue 14),
        unauthenticated = None  # authenticated against its launch record before its digest is used (plan task 8)
        pin = (self.ctx.settings.run or {}).get("paired")
        if pin:
            from fora import paired

            try:
                saved, problems = paired.authenticate(Path(str(pin)).parent)
            except Exception as error:  # noqa: BLE001
                saved, problems = None, [f"{type(error).__name__}: {error}"]
            frozen = (saved or {}).get("digest") if not problems else None
            unauthenticated = "; ".join(problems) or None
        out = {"generating_commit": code.get("commit"), "generating_dirty": code.get("dirty"),
               "generating_code_digest": code.get("code_digest"), "generating_run": run_key,
               "generating_phase": code.get("phase"),
               "run_mode": self.run_mode(), "release_commit": now.get("commit"), "release_run": self.run_key,
               "protocol_digest": frozen or (None if unauthenticated else protocol_digest(self.ctx.settings)),
               "protocol_source": "frozen at launch (protocol.json)" if frozen else
               f"unauthenticated: {unauthenticated[:300]}" if unauthenticated else "the resolved settings",
               "qualification": None, "reviews": []}
        if self.origin:  # bytes generated elsewhere: their own provenance, as recorded with them
            original = dict(self.origin.get("provenance") or {})
            out |= {"original": original, "generating_commit": original.get("generating_commit"),
                    "generating_dirty": original.get("generating_dirty"),
                    "generating_code_digest": original.get("generating_code_digest"),
                    "generating_phase": original.get("generating_phase"),
                    "generating_run": original.get("generating_run") or self.origin.get("run"),
                    "original_run_mode": original.get("run_mode"), "historical": True}
        for entry in self.st.get("history") or []:
            if entry.get("subject") != cand.id or not entry.get("record"):
                continue
            path = self.ctx.run_dir / entry["record"]
            binding = path.with_name(path.stem + ".binding.json")
            try:
                data = json.loads(binding.read_text())
            except (OSError, ValueError):
                continue
            out["reviews"].append({k: data.get(k) for k in ("record", "checkpoint", "decision", "author_models_used",
                                                            "reviewer_models_used", "independent", "same_family",
                                                            "review_status")})
        # issue 23: the review status of this release's approval (the latest C5A bound to it); only "independent" is
        # an independently verified release, whatever the run mode
        approvals = [r for r in out["reviews"] if r.get("checkpoint") == a5.APPROVAL]
        out["review_status"] = (approvals[-1].get("review_status") if approvals else None) or UNVERIFIED
        if self.accepted is not None:
            out["changes"] = self.accepted.summary()
        return out

    def first_release(self, cand: Candidate, source: str, sha: str) -> dict:
        """Issue 10: the qualification every first eligible release needs, in every run mode: the configured minimum
        of independent validation cases (ordinary and adversarial) with verified references, every gate passed, its
        reviews and C5. The evidence is a recorded comparison that ranked these exact bytes qualified (a paired run's
        common comparison, the cross step, an improve-phase promotion, a historical winner's comparison), else a
        fresh qualification run now (qualify). {"qualified", "source", "counts", "minimum", "scores", "why", ...}."""
        found = self.qualifying_decision(sha)
        if found is not None:
            return found
        return self.qualify(source, sha)

    def qualifying_decision(self, sha: str) -> dict | None:
        """A recorded comparison decision (state "decisions", newest first; or self.qualification) that ranked `sha`
        among its qualified contenders (FIRST or PROMOTE), with the counts of referenced scored cases per group."""
        minimum = {selection.ORDINARY: self.policy.min_ordinary, selection.ADVERSARIAL: self.policy.min_adversarial}
        decisions = list(reversed(self.st.get("decisions") or []))
        if self.qualification:
            decisions.insert(0, self.qualification)
        for d in decisions:
            ranked = list(d.get("ranking_sha256") or []) or ([d["winner"]] if d.get("winner") else [])
            if d.get("outcome") not in (selection.FIRST, selection.PROMOTE) or sha not in ranked:
                continue
            refs = d.get("references") or {}
            counts = {g: sum(1 for c in d.get("cases") or [] if c.get("group") == g and c.get("name") in refs)
                      for g in minimum}
            short = [f"{counts[g]} {g} validation case(s) with a verified reference, {n} required"
                     for g, n in minimum.items() if counts[g] < n]
            scores = (d.get("scores") or {}).get(sha) or {}
            return {"qualified": not short, "source": f"{d.get('kind')} decision {d.get('id')}", "decision": d.get("id"),
                    "sha256": sha, "counts": counts, "minimum": minimum, "outcome": d.get("outcome"),
                    "scores": {k: scores.get(k) for k in ("Q", "V", "A", "worst", "margin")},
                    "protocol_digest": protocol_digest(self.ctx.settings),
                    "why": "; ".join(short) if short else f"ranked qualified by {d.get('kind')} decision {d.get('id')}: "
                                                         f"{str(d.get('why'))[:300]}"}
        return None

    def qualify(self, source: str, sha: str) -> dict:
        """A fresh qualification of a first release (no comparison ranked it): one contender, no incumbent, under the
        one comparison rule (fora.selection.head_to_head) on fresh frozen ordinary and adversarial suites drawn from
        A5's generators (no model call; the suites frozen before search stay for the comparison they were made for).
        C5 already verified the public, regression and final cases, so only the scored suites run here; their gates
        (known-feasible cases, margins) apply. Too few referenced cases, an incomplete measurement, a failed gate or
        too little time: not qualified. The suites retire with the decision; failures are disclosed after it."""
        minimum = {selection.ORDINARY: self.policy.min_ordinary, selection.ADVERSARIAL: self.policy.min_adversarial}
        base = {"qualified": False, "source": "first-release qualification", "sha256": sha, "minimum": minimum,
                "counts": {g: 0 for g in minimum}, "scores": {}, "protocol_digest": protocol_digest(self.ctx.settings)}
        frozen: list[Case] = []
        opened: dict[str, str] = {}
        with self.lock:  # its own draw numbers and seed blocks: the comparison's draws are never shifted
            meta = self.st.setdefault("suites", {})
            n = int(meta.get("qualification_draws", 0))
            meta["qualification_draws"] = n + 1
        for kind in suites.SCORED_KINDS:
            try:
                drawn, info = a5.draw_suite(self.p, self.kit, self.ctx, kind, draw=1000 + n, write=False,
                                            label=f"qualification-{n}", prefix=f"q{n}-{a5.SUITES[kind]['prefix']}",
                                            block=a5.SEED_BLOCKS[f"qualification_{kind}"])
            except BudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001 - no cases: not qualified, recorded
                drawn, info = [], {"error": f"{type(error).__name__}: {str(error)[:300]}"}
            members = self.freeze_suite(kind, drawn, info, purpose="a first-release qualification") if drawn else []
            if members:
                opened[kind] = members[0].expected["suite_id"]
            frozen += members
        cases = self.labelled(frozen)
        plan = selection.plan(cases, self.policy)
        base["counts"] = dict(plan["counts"])
        if plan["hold"]:
            return base | {"why": f"hold: {plan['hold']}"}
        repeats = self.policy.repeats if plan["repeat"] else 0
        try:
            self.need("first-release qualification", self.expect(cases) + repeats * self.expect(plan["repeat"]))
        except BudgetExceeded as error:
            return base | {"why": f"no time for the qualification: {error}"}
        sealed = {c.name for c in cases}

        def measure(name: str, batch: list[Case], label: str, seed: int | None) -> Report:
            text = engine.seeded(source, seed) if seed is not None else source
            report = engine.evaluate(text, batch, slug=self.p.slug, python=self.ctx.python, checker=self.checker,
                                     workers=self.ctx.workers, keep=self.ctx.run_dir / "qualification" / sha[:12] / label)
            self.exposed(batch, report, label=f"qualification-{label}", candidate=sha[:12])
            return report

        decision = selection.head_to_head(["new"], cases, measure, incumbent=None, direction=self.p.direction,
                                          policy=self.policy, sealed=sealed,
                                          seeded={"new": selection.takes_seed(source)}, rounds=repeats,
                                          label="qualification")
        entry = self.record_decision(decision, kind="qualification", contenders={"new": sha}, incumbent=None,
                                     cases=cases, extra={"run": self.run_key, "first_release": True})
        meta = self.st.setdefault("suites", {})
        previous, previous_reports = dict(meta.get("open") or {}), self.reports
        meta["open"], self.reports = opened, {n: rep[0] for n, rep in decision["runs"].items()}
        try:  # one decision per suite: retired now, then its feasibility failures move into regression
            self.close_suites()
        finally:
            meta["open"], self.reports = previous, previous_reports
            self.save()
        prof = (decision.get("profiles") or {}).get("new") or {}
        qualified = decision["outcome"] == selection.FIRST and decision.get("winner") == "new"
        self.event("release", "first-release qualification", why=f"{sha[:12]}: {'qualified' if qualified else 'NOT qualified'}"
                   f": {decision['why'][:300]}")
        return base | {"qualified": qualified, "decision": entry["id"], "outcome": decision["outcome"],
                       "scores": {k: prof.get(k) for k in ("Q", "V", "A", "worst", "margin")},
                       "why": decision["why"][:600]}

    # ----------------------------------------------------------------- release ledger (fora.release)

    def publish(self, cand: Candidate, source: str, record: dict, *, folder: Path, final: list[Case],
                native: Report | None = None) -> dict:
        """A version that passed C5 enters the problem's release ledger. It replaces the published version only
        after winning a head-to-head against it on the same evidence: the comparison of this run when the
        published version was its anchor, else a release contest now (self.contest). The submitted file is
        then checked (fora.release.post_check: its bytes, and a replay of the public cases); a failure rolls
        the pointer back to the previous verified version. Returns the fields to merge into the C5 record.

        Issue 08: with a comparison token (self.pinned_token: a paired run's winner, a historical winner), any registry
        change since that comparison (a new regression case, another eligible solver, another publication), even one
        that keeps the incumbent hash, holds the publication: a new comparison is required (the reason is recorded).
        Every write goes against the token seen before its comparison (the pin's, the contest's, the qualification's),
        advanced ONLY by the contest's own updates recognised under the key's lock (own_update_token): the token is
        never reread. A foreign update during the contest, even beside its own suspension of the published version,
        holds the new winner and a historical winner alike; a Conflict at the write holds too (no retry against the
        newer state). Each hold keeps the newer decision and records "comparisons_required" (comparison_required).
        Issue 10: with no eligible incumbent the version is a FIRST release and must be qualified (first_release:
        the configured minimum of independent validation cases with verified references, every gate, its reviews and
        C5); otherwise it is recorded but not eligible, and the guaranteed chain designates a flagged fallback. A
        qualified first release records its absolute results and claims no gain. Issue 17: the record carries the
        version's provenance (generating commit and run, run mode, protocol digest, review identities,
        qualification)."""
        settings, slug, run = self.ctx.settings, self.p.slug, self.ctx.run_dir
        evidence = {"native.json": run / folder / "native.json", "docker.json": run / folder / "docker.json",
                    "release.json": {k: v for k, v in record.items() if not k.endswith("_obj")}}  # the C5 record
        if self.comparison:
            evidence["comparison.json"] = run / "comparison.json"
        reviews = [run / e["record"] for e in self.st["history"] if e.get("subject") == cand.id and e.get("record")]
        info = {"candidate": cand.id, "origin": cand.origin, "method": cand.method, "parent": cand.parent,
                "run": self.run_key, "phase": self.st.get("phase"), "attempt": record["attempt"],
                "why": record.get("selected_because"),
                "scores": {"selection": (self.st.get("incumbent") or {}).get("selection"), "public": record["public"],
                           "public_seconds": record["public_seconds"], "final_stress": record["final_stress"],
                           "stress": record["stress"], "regression": record["regression"],
                           "docker": record["docker"], "review": record["review"]},
                "provenance": self.provenance(cand)}
        if self.accepted is not None:  # every accepted change travels with the bytes, verifiable on its own
            evidence[changes.BUNDLE] = self.accepted.bundle
            info["authorship"] = registry._authorship(list(self.accepted.models),
                                                      [f"accepted changes ({changes.BUNDLE})"])
        h2h = None
        parent = self.parent_artifacts(cand)
        defects = [{"source": "repair", "failing": r.get("failing"), "owner": r.get("owner")}
                   for r in self.st.get("repairs") or [] if r.get("outcome") == "unresolved" and r.get("incumbent") == cand.id]
        prob = self.p if self.shared else None  # inside a track: the track's own ledger only

        def held(before: str, moved: dict, what: str, *, sha: str = record["sha256"]) -> dict:
            """Issue 08: another writer changed the registry since `before` (the token this publication's comparison
            saw, advanced only by its own updates): the newer decision stays, nothing is written against it, the
            frozen bytes and their evidence are kept (never eligible from here) and a new comparison is recorded as
            required (state "comparisons_required")."""
            why = (f"the registry changed since the comparison ({before} -> {moved.get('token')}: "
                   f"{'; '.join(moved.get('foreign') or moved.get('events') or [])[:400] or 'eligibility changed'}): a "
                   "new comparison is required on fresh evidence; the newer registry decision stays")
            self.event("release", "publication held", why=why)
            try:
                registry.save_record(settings, self.key, source.encode(), info=info | {"why": why, "claim": None},
                                     evidence=evidence, reviews=reviews, parent=parent, defects=defects)
            except Exception as error:  # noqa: BLE001 - recorded in the run
                self.event("registry", "record failed", why=f"{type(error).__name__}: {error}")
            self.comparison_required(what, before, moved, sha=sha, candidate=cand.id, why=why)
            return {"passed": True, "published": False, "version": None, "kept": None, "why_kept": why,
                    "registry_changed": moved}

        if self.pinned_token and prob is not None:  # issue 08: the comparison's token must still hold
            moved = registry_changes(settings, self.key, self.pinned_token)
            if moved["changed"]:
                return held(self.pinned_token, moved, "publication")
        elif prob is not None and self.release_token:  # task 6: no comparison token (a single-track first release, a
            moved = registry_changes(settings, self.key, self.release_token)  # release contest): the token read before
            if moved["changed"]:  # C5 ran must still hold; a foreign write during C5 holds, nothing is reread
                return held(self.release_token, moved, "publication")
        qual = None
        for _try in range(2):
            view = registry.view(settings, self.key)
            if record["sha256"] in view["suspended"]:
                why = f"suspended in the registry: {view['suspended'][record['sha256']].get('why')}"
                self.event("release", "refused", why=why)
                return {"passed": False, "published": False, "version": None, "why": why,
                        "gate": list(record["gate"]) + [why]}
            published = releases.current(settings, slug, problem=prob)  # the registry's eligible incumbent
            token = self.pinned_token or (published or {}).get("registry_token") or (view["token"] if prob else None)
            claim = None
            if published is not None and published["sha256"] == record["sha256"]:
                return {"passed": True, "published": True, "version": published["version"],
                        "ledger": "already the published version"}
            if published is not None:
                if (self.anchor and self.anchor[2] == published["sha256"] and (self.comparison or {}).get("winner") == cand.id
                        and (self.decision or {}).get("outcome") == selection.PROMOTE):
                    h2h = {"against": published["version"], "decision": "won", "accept": True, "why": self.winner_why,
                           "evidence": "comparison.json (the published version was the anchor)"}
                else:
                    h2h = self.contest(published, cand, source, final, folder=folder, native=native)
                evidence["head_to_head.json"] = h2h
                conflict = None  # issue 08: the token advances ONLY by the contest's own updates, never by a reread
                if h2h.get("own_record") is not None:  # the contest changed the registry itself (a suspension, an
                    if h2h.get("own_token") and token == h2h.get("token_before"):  # archived candidate qualified or
                        token = h2h["own_token"]  # suspended: issue 03), recognised under the key's lock
                    else:  # another writer changed the registry during the contest: its newer decision stays
                        conflict = h2h["own_record"] | {"token_before": h2h.get("token_before"), "publication": token}
                if h2h.get("suspended"):
                    claim = "the published version was suspended in the head-to-head: no improvement claimed"
                if not h2h["accept"]:
                    historical = h2h.get("historical_winner")
                    if historical and conflict is not None:  # never re-published against a newer registry decision
                        why = (f"the registry changed during the head-to-head ({conflict.get('before')} -> "
                               f"{conflict.get('token')}: {'; '.join(conflict.get('foreign') or [])[:400]}): the "
                               f"historical winner {historical['name']} is not re-published; a new comparison is "
                               "required on fresh evidence")
                        self.event("release", "historical version not re-published", why=why)
                        self.comparison_required("historical re-publication", conflict.get("before") or token, conflict,
                                                 sha=historical["sha256"], candidate=historical.get("candidate"), why=why)
                    elif historical:  # an earlier eligible version won: re-published (rechecked) against the token the
                        self.republish(historical, h2h["why"], token,  # contest saw (its own updates only), before the
                                       anchor=published["sha256"], decision=h2h.get("decision_record"))  # keep-out
                    info["provenance"]["qualification"] = {"qualified": False, "source": "lost the head-to-head against "
                                                           f"{published['version']}", "why": str(h2h.get("why"))[:300]}
                    entry = releases.keep_out(settings, slug, source, info=info | {
                        "head_to_head": {k: h2h.get(k) for k in ("against", "decision", "why")},
                        "why": f"lost the head-to-head against {published['version']}"}, evidence=evidence, reviews=reviews,
                        problem=prob, parent=parent)
                    if h2h.get("suspended") and not h2h.get("historical_winner"):
                        self.fallback(f"the published version failed the head-to-head: {h2h['why'][:200]}")
                    return {"passed": True, "published": False, "version": entry["version"], "kept": published["version"],
                            "why_kept": h2h["why"], "head_to_head": {k: h2h.get(k) for k in ("against", "decision", "why")}}
                if conflict is not None:  # won, but the registry moved during the contest: never published over it
                    return held(conflict.get("before") or token, conflict, "publication") | {
                        "head_to_head": {k: h2h.get(k) for k in ("against", "decision", "why")}}
            elif prob is not None:  # issue 10: the first eligible release of this key must be qualified
                if qual is None:
                    qual = self.first_release(cand, source, record["sha256"])
                info["provenance"]["qualification"] = qual
                evidence["qualification.json"] = qual
                if not qual["qualified"]:
                    why = f"first release not qualified: {qual['why']}"[:600]
                    try:  # the bytes and their evidence are kept, never eligible; the chain designates the fallback
                        registry.save_record(settings, self.key, source.encode(), info=info | {"why": why, "claim": None},
                                             evidence=evidence, reviews=reviews, parent=parent,
                                             defects=defects + [{"source": "qualification", "why": why}])
                    except Exception as error:  # noqa: BLE001 - recorded in the run; the chain still runs
                        self.event("registry", "record failed", why=f"{type(error).__name__}: {error}")
                    return {"passed": True, "published": False, "version": None, "kept": None, "why_kept": why,
                            "qualification": qual}
                scores = qual.get("scores") or {}
                shown = ", ".join(f"{k} {scores[k]:.6f}" for k in ("Q", "V", "A") if isinstance(scores.get(k), (int, float)))
                claim = (f"no eligible incumbent: a qualified first release ({qual['source']}; "
                         f"{qual['counts'].get(selection.ORDINARY)} ordinary + {qual['counts'].get(selection.ADVERSARIAL)} "
                         f"adversarial validation cases; absolute {shown or 'scores not recorded'}); no improvement "
                         "claimed over a missing incumbent")
            else:
                claim = "no eligible incumbent: published without claiming an improvement"
            if h2h is not None and h2h.get("accept"):
                info["provenance"]["qualification"] = {"qualified": True, "source": f"head-to-head against "
                                                       f"{h2h.get('against')}", "why": str(h2h.get("why"))[:300]}
            try:
                entry = releases.publish(settings, slug, source, info=info | {"head_to_head": h2h and {
                    k: h2h.get(k) for k in ("against", "decision", "why")}, "claim": claim}, evidence=evidence,
                    reviews=reviews, problem=prob, token=token, parent=parent, defects=defects, claim=claim,
                    expected=published["version"] if published else None)
                break
            except releases.Conflict as error:  # another writer changed the registry since the comparison
                self.event("release", "conflict", why=str(error))
                if prob is not None:  # issue 08: hold (never reread the token and retry); a new comparison is required
                    moved = registry_changes(settings, self.key, token)
                    if moved["changed"]:
                        return held(token, moved, "publication")
                    return {"passed": True, "published": False, "version": None, "kept": None,
                            "why_kept": f"not published: {error}"[:600]}
                # a track's own ledger (no registry): another version became current there; contest it
        else:
            return {"passed": True, "published": False, "version": None, "kept": None,
                    "why_kept": "the published version kept changing during the head-to-head"}
        out = {"passed": True, "published": True, "version": entry["version"],
               "replaces": published["version"] if published else None, "qualification": qual,
               "head_to_head": h2h and {k: h2h.get(k) for k in ("against", "decision", "why")}}
        mode = str(selection.section(settings, "release").get("post_check", "public"))
        if mode == "off":
            return out
        check = releases.post_check(settings, slug, self.p, self.ctx.python, mode=mode, workers=self.ctx.workers)
        out["post_check"] = {k: check.get(k) for k in ("ok", "inconclusive", "problems", "public")}
        if check["ok"] or check["inconclusive"]:
            if check["inconclusive"]:
                self.event("release", "post-release check inconclusive", why="a public run was not measured (the host "
                           "slept through it, or the published checker could not judge it)")
            return out
        problem = "post-release check failed: " + "; ".join(check["problems"])[:500]
        # A confirmed failure of the published bytes: suspended for good, then the most recent eligible earlier
        # version is proposed, rechecked against the current regression suite (fallback); none: unresolved.
        from fora import failures  # issue 21: the exact failed public cases go with the suspension
        self.suspend_hash(entry["sha256"], problem, candidate=cand.id,
                          witnesses=failures.witnesses(check, list(self.p.public)))
        if self.shared:
            back = self.fallback(problem)
        else:  # a track's own ledger: back to its previous version, as before
            try:
                back = releases.rollback(settings, slug, why=problem, expected=entry["version"])
            except (releases.NoTarget, releases.Conflict):
                back = None
        if back is None:
            self.event("release", "post-release check failed", why=f"{problem}; no eligible fallback")
            return out | {"passed": False, "published": False, "why": problem, "gate": list(record["gate"]) + [problem]}
        self.event("release", "rolled back", why=f"{entry['version']} -> {back['version']}: {problem}")
        return out | {"passed": False, "published": False, "rolled_back_to": back["version"], "why": problem,
                      "gate": list(record["gate"]) + [problem]}

    def historical_versions(self, exclude: set[str]) -> list[dict]:
        """Amendment section 1 and issue 03: every ELIGIBLE historical version of the problem in the shared registry
        (eligible, not the incumbent, never suspended) and every QUALIFIED archived candidate, each exactly once
        (registry.contenders), deduplicated by exact hash against `exclude`."""
        if not self.shared:
            return []
        out, settings = [], self.ctx.settings
        suspended = registry.view(settings, self.key)["suspended"]
        for sha, info in registry.contenders(settings, self.key, exclude=exclude):
            if sha in exclude or sha in suspended:
                continue
            try:
                text = registry.solver_bytes(settings, self.key, sha).decode()
            except (OSError, UnicodeDecodeError, registry.Refused):
                continue
            meta = (registry.record(settings, self.key, sha) or {}).get("info") or {}
            exclude = exclude | {sha}
            out.append({"name": f"hist-{sha[:12]}", "sha256": sha, "text": text, "candidate": meta.get("candidate"),
                        "version": meta.get("ledger_version") or meta.get("version"), "run": meta.get("run"),
                        "origin": meta.get("origin"), "why": (info or {}).get("why"),
                        "status": (info or {}).get("status", "eligible")})
        return out

    def archived_versions(self, exclude: set[str], *, prefix: str = "arch-") -> list[dict]:
        """The archived candidates awaiting qualification this comparison measures (module archived_versions)."""
        return archived_versions(self.ctx.settings, self.key, exclude, prefix=prefix) if self.shared else []

    def settle_archived(self, decision: dict, cases: list[Case], archived: dict[str, dict], *,
                        required: tuple[tuple[Case, ...], dict], sealed: set[str] = frozenset(),
                        label: str = "comparison") -> list[dict]:
        """Issue 03: what a comparison establishes about each archived candidate it was given, whatever won.
          - a confirmed feasibility failure (in any attempt, issue 05) on a case feasible independently of it (public,
            a witnessed or known-feasible case, a restored regression): SUSPENDED, the failing cases as witnesses
            (they join the regression suite with failed_by = its hash);
          - another hard-gate failure (runtime margin, an empty answer, inconsistency) or an incomplete measurement of
            the public cases and the registry's whole regression suite: recorded, not qualified;
          - every gate passed and every public and registry regression case measured: QUALIFIED (registry.qualify,
            the comparison's own run of these exact bytes as the recheck) when its authorship is established; with
            unknown authorship it was measured only and stays awaiting (never eligible).
        Never eligible, never the incumbent: only a win, C5 and publication do that. Returns one row per candidate
        (also state.json "archived")."""
        if not archived:
            return []
        settings, key = self.ctx.settings, self.key
        observed = decision.get("observed") or decision.get("runs") or {}
        matched = decision.get("runs") or {}
        meta = {c.name: c for c in cases}
        strict = selection.required_feasible(cases, strict=True)
        public = [c.name for c in self.p.public]
        frozen, record = required
        # Do not infer what ran by hashing paths after execution. A valid replacement file can have the same
        # name and even match a newly registered case. Only the original comparison can attest to its inputs.
        drift = list(record.get("problems") or []) + required_list.verify(frozen, record)
        active = [c for c in frozen if (c.expected or {}).get("feasible") is not False]
        for c in active:
            if meta.get(c.name) != c:
                drift.append(f"the comparison did not include the frozen required case {c.name}")
        ran = required_list.registry_names(record)
        inputs = sorted(e["content"] for e in record.get("cases", []) if e.get("id") in meta)
        rows = []
        for name, entry in archived.items():
            sha = entry["sha256"]
            row = {"name": name, "sha256": sha, "label": entry.get("label"),
                   "authorship": "known" if (entry.get("authors") or {}).get("models") else "unknown",
                   "authors": (entry.get("authors") or {}).get("models") or []}
            if name not in observed:
                rows.append(row | {"outcome": "not measured", "why": f"did not run in the {label} (held, or dropped by "
                                   "the declared time rule): still awaiting qualification"})
                continue
            reps = observed[name]
            matched_first = (matched.get(name) or [])[:1]
            results = {r.case: r for rep in matched_first for r in rep.results}
            incomplete = [c.name for c in active if c.name not in results or results[c.name].limit != c.time_limit]
            if drift or incomplete:
                rows.append(row | {"outcome": "not qualified", "why": "required evidence changed or incomplete: "
                                   + ("; ".join(drift) if drift else f"missing or changed limits {incomplete[:8]}")[:600]})
                continue
            failing = sorted(set(selection.feasibility_failures(reps, cases, known_feasible=strict,
                                                                direction=self.p.direction))
                             | {r.case for rep in reps for r in rep.results
                                if selection.measured(r) and not r.ok and r.case in strict})
            if failing:
                shown = selection.alias(failing, set(sealed))
                why = f"archived candidate failed required feasible case(s) {shown} in the {label}"
                self.suspend_hash(sha, why, witnesses=[meta[c] for c in failing if c in meta],
                                  candidate=entry.get("candidate"))
                rows.append(row | {"outcome": "suspended", "why": why, "failed": shown})
                continue
            gates = [b for b in (decision.get("blockers") or {}).get(name) or [] if b != UNKNOWN_AUTHORS]
            if gates:
                rows.append(row | {"outcome": "not qualified", "why": "hard gates: " + "; ".join(gates)[:600]})
                continue
            ok_cases = {r.case for r in results.values() if selection.measured(r) and r.ok}
            unmeasured = [name for name in public if name not in ok_cases]
            unmeasured.extend(c.name for c in active if c.name not in ok_cases and not feasibility.advisory(c))
            if unmeasured:
                rows.append(row | {"outcome": "not qualified", "why": "incomplete evidence: not measured "
                                   f"{unmeasured[:10]}"})
                continue
            if row["authorship"] != "known":
                rows.append(row | {"outcome": "measured only", "why": UNKNOWN_AUTHORS})
                continue
            recheck = {"ok": True, "sha256": sha, "regression": len(ran), "regression_cases": ran,
                       "regression_digest": record["registry"]["digest"],
                       "required": {k: record.get(k) for k in ("count", "digest", "inputs_digest", "seal", "version")},
                       "inputs": inputs, "public": len(public), "cases": len(cases), "time": _now(),
                       "source": f"{label} of {self.run_key}: every hard gate passed on the public cases, the required "
                                 "regressions and the sealed gates, the same limits and attempts as every contender"}
            try:
                registry.qualify(settings, key, sha, recheck=recheck, why=f"passed every gate of the {label} "
                                 f"({self.run_key})", actor=self.actor)
            except (registry.Refused, registry.Conflict) as error:
                rows.append(row | {"outcome": "not qualified", "why": f"the registry refused: {error}"[:600]})
                continue
            rows.append(row | {"outcome": "qualified", "why": f"passed every hard gate of the {label}; authors "
                               f"{row['authors']}"})
        for row in rows:
            self.event("registry", f"archived candidate {row['outcome']}", why=f"{row['sha256'][:12]}: {row['why']}"[:400])
        with self.lock:
            self.st.setdefault("archived", []).extend(dict(r, time=_now(), comparison=label) for r in rows)
        self.save()
        return rows

    def republish(self, entry: dict, why: str, token: str | None, *, anchor: str | None,
                  decision: dict | None = None) -> dict:
        """An earlier eligible version won a comparison: a winner like any other (amendment section 5). Its exact
        bytes go through C5 (historical_release: all public cases, the required regressions and a fresh final suite
        bound to it, natively and in Docker) and are re-published through the registry against `token`, the token the
        comparison saw. A C5 failure keeps the eligible incumbent; no runner-up is ranked on the opened suite."""
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        result = historical_release(self.p, self.ctx.settings, self.ctx.run_dir / "historical" / entry["sha256"][:12],
                                    entry, kit=kit, formulation=self.ctx.run_dir / FORMULATION, python=self.ctx.python,
                                    log=self.ctx.log, workers=self.ctx.workers, deadline=self.full, token=token,
                                    anchor=anchor, why=why, decision=decision, kit_runs=self.ctx.kit_runs)
        done = bool(result.get("passed") and result.get("published"))
        self.event("release", "historical version re-published" if done else "historical version not re-published",
                   why=f"{entry['name']}: " + (f"C5 PASS, {result.get('version')}" if done else
                                               str(result.get("why_kept") or result.get("why"))[:300]))
        return result

    def contest(self, published: dict, cand: Candidate, source: str, final: list[Case], *, folder: Path,
                native: Report | None = None) -> dict:
        """Head-to-head of a verified version with the published one (the registry's incumbent: another run's,
        another worktree's, or imported) under the one comparison rule (fora.selection.head_to_head). The scored
        cases are fresh, frozen ordinary and adversarial validation suites (`validation_cases`: never the suites
        of an earlier comparison, never the opened C5 final suite, which verifies the new version alone); public,
        tiny, regression and the sealed C2 set are weight-0 gates; the same limits, repeats and seeds. The suites
        retire with the decision. A confirmed feasibility failure of the published version suspends it (the
        no-incumbent rule then applies)."""
        policy, direction, run = self.policy, self.p.direction, self.ctx.run_dir
        kit = self.kit or Kit(invariants=[], verifier="", tiny=[], stress=[])
        before = registry.view(self.ctx.settings, self.key)["token"] if self.shared else None
        validation = self.validation_cases(purpose="the release contest")
        # the ONE required regression list (this run's kit and the registry's suite, deduplicated by content): the
        # same hard gates for every contender, and what qualifies an archived candidate (issue 03)
        frozen = self.required_set() if self.shared else None
        required = list(frozen[0]) if frozen is not None else list(kit.regression)
        cases = self.labelled([*self.p.public, *kit.tiny, *required, *validation,
                               *(kit.stress if policy.sealed else [])])
        sealed = {c.name for c in (*kit.stress, *validation)}
        plan = selection.plan(cases, policy)
        repeats = policy.repeats if plan["repeat"] else 0
        base = {"against": published["version"], "accept": False, "decision": "lost", "repeats": repeats,
                "outcome": selection.HOLD}
        if plan["hold"]:
            why = f"hold: {plan['hold']}; the published version stays"
            self.event("release", "head-to-head", why=f"{cand.id} vs published {published['version']}: {why}")
            self.record_decision({"outcome": selection.HOLD, "why": why, "plan": plan, "settings": policy.record()},
                                 kind="release", contenders={"published": published["sha256"],
                                                             "new": releases.sha256(source)},
                                 incumbent="published", cases=cases,
                                 extra={"run": f"{self.p.slug}/{self.ctx.run_dir.name}", "against": published["version"]})
            return base | {"why": why}
        # Expected time: the new version's C5 run times where measured (x1.5), else the limit; both contenders.
        seen = {r.case: r.seconds for r in (native.results if native else []) if r.measured}

        def expect(rows: list[Case]) -> float:
            return sum(min(c.time_limit, 1.5 * seen[c.name]) + 5 if c.name in seen else c.time_limit + 5
                       for c in rows) / max(1, self.ctx.workers) + 15

        try:
            self.need("release head-to-head", 2 * (expect(cases) + repeats * expect(plan["repeat"])))
        except BudgetExceeded as error:
            return base | {"why": f"no time for the head-to-head ({error}); the published version stays"}
        texts = {"published": releases.source(self.ctx.settings, self.p.slug, published["version"], problem=self.p,
                                              sha=published["sha256"]), "new": source}
        common = dict(slug=self.p.slug, python=self.ctx.python, checker=self.checker, workers=self.ctx.workers)

        ids = {"published": published.get("candidate") or published["sha256"][:12], "new": cand.id}
        # amendment section 1: every eligible historical version joins the same comparison (deduplicated by hash)
        historical = {h["name"]: h for h in self.historical_versions({published["sha256"], releases.sha256(source)})}
        if historical:
            try:
                self.need("release head-to-head with the historical versions",
                          (2 + len(historical)) * (expect(cases) + repeats * expect(plan["repeat"])))
            except BudgetExceeded as error:
                self.event("release", "historical versions left out", why=f"{sorted(historical)}: {error}")
                historical = {}
        # issue 03: archived candidates awaiting qualification are measured once, under the same gates, and settled
        archived = {h["name"]: h for h in self.archived_versions(
            {published["sha256"], releases.sha256(source)} | {h["sha256"] for h in historical.values()})}
        left_out = [{k: h.get(k) for k in ("name", "sha256", "label", "excluded")} for h in archived.values()
                    if h.get("excluded")]
        archived = {n: h for n, h in archived.items() if not h.get("excluded")}
        if archived:
            try:
                self.need("release head-to-head with the archived candidates",
                          (2 + len(historical) + len(archived)) * (expect(cases) + repeats * expect(plan["repeat"])))
            except BudgetExceeded as error:
                left_out += [{"name": n, "sha256": h["sha256"], "excluded": f"no time: {error}"} for n, h in archived.items()]
                archived = {}
        blocked = {n: [UNKNOWN_AUTHORS] for n, h in archived.items() if not (h.get("authors") or {}).get("models")}
        for name, entry in {**historical, **archived}.items():
            texts[name] = entry["text"]
            ids[name] = entry.get("candidate") or entry["sha256"][:12]

        def measure(name: str, batch: list[Case], label: str, seed: int | None) -> Report:
            text = engine.seeded(texts[name], seed) if seed is not None else texts[name]
            report = engine.evaluate(text, batch, keep=run / folder / "contest" / name / label, **common)
            self.exposed(batch, report, label=f"contest-{name}-{label}", candidate=ids[name])
            return report

        suspended = registry.view(self.ctx.settings, self.key)["suspended"]
        decision = selection.head_to_head(["published", "new", *historical, *archived], cases, measure,
                                          incumbent="published", direction=direction, policy=policy, sealed=sealed,
                                          seeded={n: selection.takes_seed(t) for n, t in texts.items()},
                                          extra_blockers=blocked, rounds=repeats, label="contest")
        drift = list(frozen[1].get("problems") or []) + required_list.verify(*frozen) if frozen is not None else []
        if drift:
            decision.update(outcome=selection.HOLD, winner=None, suspend=None, fallback=None, rows={},
                            why="required evidence changed or incomplete: " + " / ".join(drift)[:600])
        if decision["suspend"] and published["sha256"] not in suspended:
            failing = [c for c in cases if c.name in decision["incumbent_failures"]]
            self.suspend_hash(published["sha256"], f"confirmed feasibility failure in a release head-to-head on "
                              f"{selection.alias(decision['incumbent_failures'], sealed)}", witnesses=failing,
                              candidate=published.get("candidate"))
        settled = self.settle_archived(decision, cases, archived, required=frozen, sealed=sealed,
                                       label="release contest") if archived and frozen is not None else []
        qualified_now = {r["name"] for r in settled if r["outcome"] == "qualified"}
        own_token = own_record = None
        if before is not None and (settled or decision["suspend"]):  # this contest's own registry updates only
            own_token, own_record = own_update_token(self.ctx.settings, self.key, before, actor=self.actor,
                                                     sha=published["sha256"],
                                                     archived={h["sha256"] for h in archived.values()})
        accept = decision["outcome"] in (selection.PROMOTE, selection.FIRST) and decision["winner"] == "new"
        winner = decision["winner"] if decision["outcome"] in (selection.PROMOTE, selection.FIRST) else None
        won_by = winner if winner in historical or winner in qualified_now else None
        measured = {**historical, **archived}
        historical = {**historical, **{n: archived[n] for n in qualified_now}}
        verdict = (decision.get("rows") or {}).get("new") or {}
        profiles = decision["profiles"]
        summary = lambda prof: {k: prof.get(k) for k in ("Q", "V", "A", "mean", "worst", "margin", "noise", "failures",
                                                         "unmeasured")}
        result = base | {"accept": accept, "decision": "won" if accept else "lost", "outcome": decision["outcome"],
                         "why": decision["why"] if not verdict else verdict.get("why", decision["why"]),
                         "gain": verdict.get("gain"), "required": verdict.get("required"),
                         "suspended": bool(decision["suspend"]),
                         "cases": len(cases), "sealed": len(sealed & {c.name for c in cases}), "repeats": repeats,
                         "repeat_cases": selection.alias([c.name for c in plan["repeat"]], sealed),
                         "scored": selection.alias(plan["scored"], sealed), "excluded": len(plan["excluded"]),
                         "new": summary(profiles.get("new") or {}) | {"blockers": decision["blockers"].get("new")},
                         "published": summary(profiles.get("published") or {}),
                         "historical": [{"name": n, "sha256": h["sha256"], "version": h.get("version"),
                                         **summary(profiles.get(n) or {})} for n, h in historical.items()],
                         "historical_winner": historical[won_by] if won_by else None,
                         "archived": settled + left_out, "token_before": before, "own_token": own_token,
                         "own_record": own_record}
        if won_by:
            result["why"] = f"an earlier eligible version {won_by} won: {decision['why']}"
        elif winner in archived:
            result["why"] = (f"the archived candidate {winner} ranked first but was not qualified "
                             f"({next((r['why'] for r in settled if r['name'] == winner), 'not settled')}): nothing is "
                             "published from it; the published version stays")
        result["decision_record"] = self.record_decision(
            decision, kind="release", contenders={"published": published["sha256"], "new": releases.sha256(source),
                                                  **{n: h["sha256"] for n, h in measured.items()}},
            incumbent="published", cases=cases,
            extra={"run": f"{self.p.slug}/{self.ctx.run_dir.name}", "against": published["version"],
                   "historical": [h["sha256"] for h in historical.values()],
                   "archived": [h["sha256"] for h in archived.values()]})
        comparison_reports = self.reports  # the suites retire now; failures on them are disclosed after the decision
        self.reports = {n: rep[0] for n, rep in decision["runs"].items()}
        try:
            self.close_suites()
        finally:
            self.reports = comparison_reports
        self.event("release", "head-to-head", why=f"{cand.id} vs published {published['version']}: "
                   f"{result['decision']}: {result['why']}")
        return result

    def feature_counts(self) -> dict[str, int]:
        """Case name -> number of features it exercises (from the coverage measurements)."""
        try:
            rows = json.loads((self.ctx.run_dir / "a5_private" / "coverage-rows.json").read_text())
        except (OSError, ValueError):
            return {}
        return {name: sum(bool(v) for v in (row.get("schema") or {}).values())
                + sum(bool(v) for v in (row.get("detected") or {}).values()) for name, row in rows.items()}

    def final_stress(self, kit: Kit, attempt: int, candidate: str | None = None) -> list[Case]:
        """C5's fresh final suite: A5's private stress generator on new seeds plus `[data.suites] final_typical`
        typical case(s) from A5's ordinary validation generator (no model call), frozen in the suite store (verified
        witnesses only, no input seen before under any role, run or track) and bound to the one candidate it
        verifies (`candidate`, its sha256). The checks of a validation suite apply (review P1, 22 December): each
        case is checked against the lineage of the generator that made it (the stress generator's version and
        normalized fingerprint; a typical case's, through `made_by`), so a case of a generator that made training
        cases anywhere is a related training variant and is dropped, and while the shared exposure records are
        UNKNOWN no case is certified. An empty suite is rejected and one below the minimum is short: both set
        self.final_problem (C5 holds; a redraw from the same generators could not change their lineage). Recorded
        in state "datasets"; coverage updated."""
        self.final_problem = ""
        try:
            drawn = list(a5.final_stress(self.p, kit, self.ctx, attempt=attempt))
        except BudgetExceeded:
            raise
        except Exception as error:
            self.event("C5", "no final stress set", why=f"{type(error).__name__}: {str(error)[:300]}")
            drawn = []
        typical, info = [], {}
        try:
            count = max(0, int(self.suite_settings().get("final_typical", 1)))
        except (TypeError, ValueError):
            count = 1
        if count:
            try:
                typical, info = a5.draw_suite(self.p, kit, self.ctx, VALIDATION, draw=attempt, write=False,
                                              as_kind=STRESS, knobs=(a5.FINAL_TYPICAL_KNOBS * count)[:count],
                                              label=f"final-{attempt}", prefix=f"final{attempt}-t",
                                              block=a5.SEED_BLOCKS["final_typical"])
            except BudgetExceeded:
                raise
            except Exception as error:  # noqa: BLE001
                self.ctx.log(f"C5: no typical final case: {type(error).__name__}: {error}")
        drawn += typical
        overlap = {c.name for c in kit.stress} & {c.name for c in drawn}
        drawn, dropped = _disjoint([c for c in drawn if c.name not in overlap], [*self.p.public, *kit.stress, *kit.regression])
        measured, _features = self.case_features(drawn) if drawn else ({}, [])
        records = {}
        for path in [*(self.ctx.run_dir / "a5_private" / "final").glob(f"{attempt}/records.json"),
                     *(self.ctx.run_dir / "a5_private" / "suites").glob(f"*/final-{attempt}/records.json")]:
            records |= instances.records(path.parent)
        per_case = {c.name: {k: (records.get(c.name) or {}).get(k) for k in ("seed", "knobs", "levels", "measures",
                                                                            "checker_seconds", "checker_mb")}
                    | measured.get(c.name, {}) for c in drawn}
        generator = {"role": "a5:stress" + (" + a5:validation" if typical else ""),
                     "family": "A5 stress generator (final knobs)" + (" + A5 ordinary generator (typical)" if typical else ""),
                     "version": digest(kit.generator) if kit.generator else None, "typical": (info or {}).get("version"),
                     "fingerprint": suites.generator_fingerprint(kit.generator) if kit.generator else None}
        # the typical case(s) come from A5's ordinary generator: checked against ITS lineage (version, and the
        # fingerprint of the source at its path), not the stress generator's
        typical_gen = {"role": "a5:validation", "family": (info or {}).get("family") or "A5 ordinary generator",
                       "version": (info or {}).get("version"), "path": (info or {}).get("path")}
        made_by = {c.name: typical_gen for c in typical} if typical else None
        final: list[Case] = []
        entry = {"made_by": "A5", "purpose": f"sealed final suite of C5 attempt {attempt}", "attempt": attempt}
        try:
            frozen = self.suite_store.freeze(suites.FINAL, drawn, run=self.run_key, track=self.track, generator=generator,
                                       info=per_case, minimum=self.suite_minimum(suites.FINAL),
                                       purpose=f"C5 attempt {attempt}", made_by=made_by)
            final, record = frozen["cases"], frozen["suite"]
            entry |= {"suite": record["id"], "sufficient": record["sufficient"], "minimum": record["minimum"]}
            if frozen["dropped"]:
                entry["rejected_cases"] = len(frozen["dropped"])
            if candidate:
                self.suite_store.bind(record["id"], candidate)
            if not record["sufficient"]:
                reasons = sorted({why.split(":")[0] for why in frozen["dropped"].values()})  # no sealed case name
                self.final_problem = (f"final suite {record['id']} has {len(final)} verified case(s), fewer than the "
                                      f"{record['minimum']} required"
                                      + (f" ({len(frozen['dropped'])} dropped: {'; '.join(reasons)[:300]})"
                                         if reasons else ""))
        except suites.EmptySuite as error:
            self.final_problem = f"final suite rejected (empty): {str(error)[:300]}"
            entry["rejected"] = str(error)[:300]
        except suites.Bound as error:
            self.final_problem = str(error)
            final = []
        entry = _dataset("A5", entry["purpose"], final) | entry
        if dropped:
            entry["dropped"] = dropped
        self.st.setdefault("datasets", {}).setdefault("stress_c5", []).append(entry)
        self.save()
        if self.final_problem:
            self.event("C5", "final suite", why=self.final_problem)
        if final:
            self.coverage(final=final)
        if combined.advisory(self.ctx.settings):  # the typical final cases stay gates
            ordinary = {c.name for c in typical}
            final = [c if c.name in ordinary else feasibility.advise([c])[0] for c in final]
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


CODE_AUTHORS = ("A2", "A3", "A4")  # a finding they own is about the reviewed source (review reuse, plan task 7)


def failure_diagnostics(report: Report | None) -> list:
    """Plan task 7: every row's complete diagnostics, in order: the case, the engine status, the failure class, the
    COMPLETE checker message, the exit code and the signal. Unlike _Run.signature (digits normalised, the first 48
    characters: loops only), another vehicle id, duration or the tail of a vector is another diagnosis."""
    if report is None:
        return []
    return [[r.case, r.status, _failure_class(r), r.message, r.exit_code, r.signal] for r in report.results]


def _sha_json(value) -> str:
    """The full SHA-256 of a value's canonical JSON."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _failure_class(r) -> str:
    """The engine status, or "empty" when a rejected answer's decisions are empty (fora.feasibility)."""
    if r.status == "infeasible" and r.solution and feasibility.emptiness(r.solution)["empty"]:
        return feasibility.EMPTY
    return r.status


def _sha(path: str) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    except OSError:
        return ""


def _sha_file(path) -> str | None:
    """The full SHA-256 of a file's bytes, or None when it cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def code_revision(root=None) -> dict:
    """The code running here, as fora.config.code_revision states it (issue 14): the digest of every fora/**/*.py and
    the git commit and dirty flag of the package's worktree. Never a branch name: provenance is a commit and a code
    digest, not a label that moves. `root` is accepted for callers that name a worktree; the package is what runs."""
    try:
        found = config.code_revision()
    except Exception:  # noqa: BLE001 - provenance is then unknown, never guessed
        return {"commit": None, "dirty": None, "code_digest": None}
    return {"commit": found.get("commit"), "dirty": found.get("dirty"), "code_digest": found.get("digest")}


def protocol_digest(settings) -> str:
    """The comparison protocol a decision ran under: the selection rule's settings ([selection]: weights, gains,
    margins, minimum case counts, repeats, retries), the suite minimums ([data.suites]) and the paired audit mode."""
    policy = selection.Policy.from_settings(settings).record()
    suites_ = dict(((settings.data or {}).get("suites")) or {})
    audit = str((getattr(settings, "paired", None) or {}).get("audit", AUDIT_DEFAULT))
    return hashlib.sha256(json.dumps({"selection": policy, "suites": suites_, "audit": audit}, sort_keys=True,
                                     default=str).encode()).hexdigest()


def role_models(run_dir: Path, role: str, *, since: float) -> list[str]:
    """The models that ANSWERED calls of exactly `role` (a sub-role such as a5:release) in the run's call record
    since `since`, first first. Another role's answer (an audit, a dispute) never counts for this one."""
    found: list[str] = []
    try:
        lines = (Path(run_dir) / "calls.jsonl").read_text(errors="replace").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or "error" in row or row.get("role") != role or not row.get("model"):
            continue
        if float(row.get("time") or 0.0) < since:
            continue
        model = str(row.get("answered") or row["model"])
        if model not in found:
            found.append(model)
    return found


def _alias(answered: str, requested: str) -> bool:
    """The answering model id names the requested model (itself or a dated alias of it, e.g. gpt-6.3-astra-20261201)."""
    return answered == requested or answered.startswith(requested + "-")


def role_fallbacks(run_dir: Path, role: str, *, since: float) -> list[dict]:
    """Plan task 8: the calls of exactly `role` since `since` that another model answered than the one requested
    (a silent provider fallback; a dated alias of the requested id is no fallback): [{"requested", "answered"}]."""
    found: list[dict] = []
    try:
        lines = (Path(run_dir) / "calls.jsonl").read_text(errors="replace").splitlines()
    except OSError:
        return found
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or "error" in row or row.get("role") != role or not row.get("model"):
            continue
        if float(row.get("time") or 0.0) < since:
            continue
        requested, answered = str(row["model"]), str(row.get("answered") or row["model"])
        pair = {"requested": requested, "answered": answered}
        if not _alias(answered, requested) and pair not in found:
            found.append(pair)
    return found


# Issue 23: the review status of a release approval (binding, state.json release record, registry provenance and every
# manifest). Only "independent" is an independently verified release; the others are labelled, never presented as one.
INDEPENDENT, SAME_FAMILY, UNVERIFIED = "independent", "same-family", "unverified"


def review_status(binding: dict) -> tuple[str, str | None]:
    """(review_status, why it is not an independent approval) of a release approval's binding, in every run mode and
    from what actually happened, never from the configuration: "unverified" when no reviewer model answered the
    approval call, the models that wrote the bytes are not recorded, or the approval is not bound to the full SHA-256
    and the parent of these bytes; "same-family" when the reviewer shares a model family with the authors (a
    self-review, also through an alias or a fallback); else "independent". Plan task 8 (bindings that record these
    fields): also "unverified" when another model than the one requested answered the approval call (a silent
    provider fallback, "reviewer_fallback"), when the bound parent is not the expected parent or explicit root
    ("expected_parent"), or when no authenticated protocol is bound ("protocol_digest" None)."""
    reviewer = [str(m) for m in binding.get("reviewer_models_used") or [] if m]
    authors = [str(m) for m in binding.get("author_models_used") or [] if m]
    if not reviewer:
        return UNVERIFIED, "no reviewer model answered the approval call: the independent review is missing"
    if not authors:
        return UNVERIFIED, ("no author identity: the models that wrote these bytes are not recorded, so the reviewer's "
                            "independence cannot be established")
    shared = {config.family(m) for m in reviewer} & {config.family(m) for m in authors}
    if shared:
        return SAME_FAMILY, (f"self-review: the reviewer ({reviewer}) shares the model family {sorted(shared)} of the "
                             f"authors ({authors})")
    if binding.get("reviewer_fallback"):
        shown = ", ".join(f"{f.get('answered')} for {f.get('requested')}" for f in binding["reviewer_fallback"][:3])
        return UNVERIFIED, f"a silent provider fallback answered the approval call ({shown}): not the requested reviewer"
    if binding.get("unbound") or not re.fullmatch(r"[0-9a-f]{64}", str(binding.get("artifact_sha256") or "")):
        return UNVERIFIED, "the approval is not bound to the full SHA-256 and the parent of these bytes"
    if "expected_parent" in binding and binding.get("expected_parent") != binding.get("parent"):
        return UNVERIFIED, (f"the approval binds parent {binding.get('parent')!r}, not the expected "
                            f"{binding.get('expected_parent')!r} (a missing or changed parent never stands for a root)")
    if "protocol_digest" in binding and not binding.get("protocol_digest"):
        return UNVERIFIED, "the approval is not bound to an authenticated protocol"
    return INDEPENDENT, None


def independent_required(settings) -> bool:
    """Whether a release must be independently verified to proceed: always in a paired run; elsewhere when
    `[release] independent_review` is "require" (default "label": a non-independent release proceeds, labelled)."""
    if (getattr(settings, "run", None) or {}).get("paired"):
        return True
    return str(selection.section(settings, "release").get("independent_review", "label")).lower() != "label"


def release_review_status(settings, key: dict, sha: str | None) -> str | None:
    """The review_status of the release that AUTHORIZED these bytes (issue 23 with issue 17): the provenance of the
    publication record the registry names for them (registry.publication: identical bytes republished under a later
    approval carry that approval's status there), else the record's own provenance (released before publication
    records were kept). None: not recorded, e.g. released before issue 23."""
    return registry.review_status(settings, key, sha)


def recorded_authors(settings, key: dict, sha: str) -> dict:
    """Who wrote these exact bytes, recovered from the registry's record of them: the models that actually answered
    the author roles, as stated by every review binding kept with the record (author_models_used of a binding bound to
    these bytes or to the recorded candidate), else by the author calls of the run that made them (when its call
    record is still readable), else by the authorship provenance recorded at import (registry.authorship: an
    archive's own call records). {"models": [...], "sources": [...]}; no models: authorship cannot be established."""
    record = registry.record(settings, key, sha) or {}
    info = record.get("info") or {}
    candidate = info.get("candidate")
    folder = registry.record_dir(settings, key, sha) / "reviews"
    models: list[str] = []
    sources: list[str] = []
    for name in record.get("reviews") or []:
        if not str(name).endswith(".binding.json"):
            continue
        try:
            binding = json.loads((folder / name).read_text())
        except (OSError, ValueError):
            continue
        bound = binding.get("artifact_sha256")
        if (bound and bound != sha) or binding.get("scope") == changes.SCOPE:  # one change's writer, not every author
            continue
        if not bound and candidate and binding.get("subject") != candidate:
            continue
        used = [str(m) for m in binding.get("author_models_used") or [] if m]
        if used:
            sources.append(f"review binding {name}")
            models += [m for m in used if m not in models]
    if not models and info.get("run") and record.get("worktree"):
        run = Path(str(record["worktree"])) / "runs" / str(info["run"])
        roles = [r for author in ("A1", "A2", "A3", "A4", "A6") for r in tracks.author_roles(author)]
        try:
            used = tracks.models_used(run, roles) if run.is_dir() else []
        except Exception:  # noqa: BLE001 - an unreadable call record establishes nothing
            used = []
        if used:
            sources.append(f"author calls of run {info['run']}")
            models += used
    if not models:  # authorship provenance recorded when the bytes were imported (fora.registry.authorship)
        known = registry.authorship(settings, key, sha)
        if known.get("models"):
            sources.append("authorship recorded at import: " + "; ".join(known.get("sources") or []))
            models += [m for m in known["models"] if m not in models]
    return {"models": models, "sources": sources}


def _changes_since(settings, key: dict, token: str) -> tuple[dict, list[dict]]:
    """(the key's view, its eligibility-changing history events after `token`'s generation), read while holding the
    key's lock, so the two are one consistent snapshot (no writer can come in between)."""
    try:
        generation = int(str(token).split(":", 1)[0])
    except ValueError:
        generation = -1
    with registry.locked(settings, key):
        view = registry.view(settings, key)
        events = registry.history(settings, key)
    return view, [e for e in events if isinstance(e.get("generation"), int) and e["generation"] > generation]


def _event_text(event: dict) -> str:
    return (f"{event.get('action')} {str(event.get('sha') or '')[:12]} (generation {event.get('generation')}, "
            f"{event.get('actor')}): {str(event.get('why') or '')[:120]}")


def registry_changes(settings, key: dict, token: str) -> dict:
    """What changed in the registry since a comparison saw `token` (issue 08): {"changed" (the token moved), "token"
    (now), "events" (each eligibility change since: publication, new eligible version, suspension, new regression
    witnesses, rollback)}. Any change means the comparison no longer describes the registry: a new one is required."""
    view, events = _changes_since(settings, key, token)
    return {"changed": view["token"] != token, "token": view["token"], "events": [_event_text(e) for e in events]}


def run_key_of(settings, run_dir: Path) -> str:
    """A run folder's key: its path under the settings' runs/ ("<slug>/<run id>", "<slug>/<run id>/<track>" for a
    paired run's track, ".../final" for its common comparison), else the folder's name. Unique across runs."""
    try:
        return str(Path(run_dir).resolve().relative_to(Path(settings.runs_dir).resolve()))
    except (ValueError, OSError):
        return Path(run_dir).name


def actor_of(settings, run_dir: Path) -> str:
    """The registry actor of the coordinator working in `run_dir` (`_Run.actor`): "coordinator <run key>"."""
    return f"coordinator {run_key_of(settings, run_dir)}"


def own_update_token(settings, key: dict, token: str, *, actor: str, sha: str,
                     archived: set[str] | frozenset = frozenset(),
                     experiment: set[str] | frozenset = frozenset()) -> tuple[str | None, dict]:
    """The token a comparison publishes against after ITS OWN suspension of its incumbent `sha` (issue 08). Read under
    the key's lock: every eligibility change since `token` must be that very update (a suspension of `sha`, or its
    witnesses joining the regression suite) by `actor`, or the comparison's own settlement of the `archived`
    candidates it measured (their qualification, or their suspension and witnesses; issue 03); the token after them
    is then the comparison's token. Any other change (another eligible solver, a new regression case, a publication):
    (None, why) - a new comparison is required, because the comparison no longer describes the registry.

    `experiment`: the actors of the SAME paired experiment whose changes the caller has verified (fora.paired
    finalize: this run's tracks, "coordinator <slug>/<run id>/<track>", when the track's own state records the
    suspension). Their suspension of the pinned incumbent `sha` and its witnesses joining the regression suite are the
    experiment's own update too: the common comparison ran after them (its shortlist dropped the suspended control, its
    required list already read the registry's suite), so they never make it stale. Nothing else of theirs is own: a
    suspension of another hash, a publication or any other change stays foreign. The record lists those events apart
    ("experiment") with the regression rows they added or noted ("experiment_regressions"), so the caller can make
    sure the winner faces every one of them before release."""
    view, events = _changes_since(settings, key, token)
    mine = {sha} | set(archived)
    sibling = {a for a in experiment if a and a != actor}

    def by_experiment(e: dict) -> bool:
        return bool(sha) and e.get("actor") in sibling and e.get("action") in ("suspend", "regression") \
            and e.get("sha") == sha

    foreign = [e for e in events if not by_experiment(e) and not (e.get("actor") == actor and (
        (e.get("action") in ("suspend", "regression") and e.get("sha") in mine)
        or (e.get("action") == "qualified" and e.get("sha") in set(archived))))]
    shared = [e for e in events if by_experiment(e)]
    rows = sorted({str(n) for e in shared if e.get("action") == "regression"
                   for n in [*(e.get("witnesses") or []), *(e.get("failed_by_noted") or [])] if n})
    record = {"before": token, "token": view["token"], "own": [_event_text(e) for e in events if e not in foreign],
              "foreign": [_event_text(e) for e in foreign], "experiment": [_event_text(e) for e in shared],
              "experiment_regressions": rows}
    return (None, record) if foreign else (view["token"], record)


def _replay_matches(cases, report: Report) -> bool:
    """C5 needs one result per requested case at its own limit. Keep sealed case names out of hold messages."""
    expected = Counter((c.name, c.kind, c.time_limit) for c in cases)
    actual = Counter((r.case, r.kind, r.limit) for r in report.results)
    return expected == actual and len({c.name for c in cases}) == len(cases)


def required_regressions(problem, settings, kits, *, reserved=(), base=None) -> tuple[tuple[Case, ...], dict]:
    """ONE immutable list of the regression cases a release must run (C5 natively, its Docker replay, a comparison's
    gates and a rollback's recheck): the regression cases of each (label, kit) in `kits`, in order (this run's kit,
    then another track's), then the registry's regression suite of the key, deduplicated by canonical input content,
    unique ids (a same-name case with other content is suffixed with its content hash, so both run); `base`: an earlier
    list (cases, record) whose ids are kept (name collisions resolved once). Unavailable required evidence (issue 07:
    a corrupt, truncated, removed or unsealed registry index, a missing input or witness) is listed in
    record["problems"]: the caller HOLDS. fora.required.build has the details."""
    return required_list.build(problem, settings, kits, reserved=reserved, base=base)


def _dataset(made_by: str, purpose: str, cases: list[Case]) -> dict:
    """A dataset's record in state.json: who made it, what it is for, its cases and their content hashes."""
    return {"made_by": made_by, "purpose": purpose, "cases": [c.name for c in cases],
            "sha256": {c.name: _sha(c.path) for c in cases},
            "witnessed": sum(1 for c in cases if (c.expected or {}).get("feasible") is True)}


SCALE_PRIORITY = {a6.NEAR_FAILURE: 0, "large": 1, a6.EXTREME: 2, "medium": 3}  # gate order of the scale labels


def _scale_label(record: dict | None) -> str | None:
    """What a scale case stands for: its tier when it achieved it ("near-failure", "large", "medium", "extreme"; a
    legacy "regression" record counts as near-failure and a record without a status as achieved), "extreme" when it
    overshot its target, "<tier> (undersized)" when it fell short (it never stands in for the tier); None for a case
    of no tier."""
    tier = a6.tier_of(record)
    if not tier:
        return None
    status = (record or {}).get("status") or "achieved"
    if status == "achieved":
        return tier
    return a6.EXTREME if status == a6.EXTREME else f"{tier} ({status})"


def _shape_error(record: dict) -> float:
    """The worst ratio between a scale case's achieved and target dimensions (1 = exact; 0 without a target shape)."""
    target, actual = (record or {}).get("target") or {}, (record or {}).get("dims") or {}
    ratios = [actual.get(p, 0) / n for p, n in target.items() if isinstance(n, (int, float)) and n > 0 and p != "size"]
    return max((max(r, 1 / r) if r > 0 else math.inf for r in ratios), default=0.0)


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


# Validator statuses that reject an A4 module before any C4 review (issue 15; plan task 12 adds "inconclusive").
REJECTED_CHECKS = ("refuted", "incomplete", "inconclusive")


def a4_applicable_safe(candidate: Candidate) -> bool:
    try:
        return bool(a4.applicable(candidate))
    except Exception:
        return False


UNKNOWN_AUTHORS = ("unknown authorship: the bytes' authors cannot be established, so no independent review is "
                   "possible: measured only, never qualified, never eligible, never a winner (issue 03)")


def archived_versions(settings, key: dict, exclude: set[str], *, prefix: str = "arch-") -> list[dict]:
    """Issue 03: the archived candidates that a comparison measures and may QUALIFY: those awaiting qualification and
    those qualified against an older regression suite (registry.awaiting; registry.contenders lists the current
    qualified ones), never the incumbent, an eligible or suspended hash, one already in `exclude`, each once. Entries
    carry the exact bytes ("text"), the recovered authorship ("authors": recorded_authors) and "awaiting": True; a
    candidate that cannot be measured or can never qualify (unreadable bytes, a recorded failure on the current
    regression suite) is returned with "excluded" and its reason. Importing never made any of them eligible."""
    view = registry.view(settings, key)
    listed = {sha for sha, _ in registry.contenders(settings, key)}
    taken = set(exclude) | listed | set(view["eligible"]) | set(view["suspended"]) | {view["incumbent"]}
    out = []
    for sha, entry in registry.awaiting(settings, key):
        if sha in taken:
            continue
        taken.add(sha)
        meta = (registry.record(settings, key, sha) or {}).get("info") or {}
        row = {"name": f"{prefix}{sha[:12]}", "sha256": sha, "awaiting": True, "status": entry.get("status"),
               "label": entry.get("label"), "since": entry.get("since"), "candidate": meta.get("candidate"),
               "origin": meta.get("origin") or "archive", "version": meta.get("label") or f"archived {sha[:12]}",
               "run": meta.get("run"), "why": entry.get("why")}
        failed = registry.failures(settings, key, sha)
        if failed:
            out.append(row | {"excluded": f"recorded failure(s) on the current regression suite "
                                          f"{[f['name'] for f in failed]}: it can never qualify"})
            continue
        try:
            row["text"] = registry.solver_bytes(settings, key, sha).decode()
        except (OSError, UnicodeDecodeError, registry.Refused) as error:
            out.append(row | {"excluded": f"its bytes cannot be read: {type(error).__name__}: {error}"})
            continue
        if meta.get("recomposed_from"):  # plan task 9: a recomposition is measured only after its exact-byte check
            check = registry.verify_recomposition(settings, key, sha)
            row |= {"recomposed_from": meta["recomposed_from"],
                    "exact": {k: check.get(k) for k in ("ok", "original", "loader", "format", "source", "why")}}
            if not check["ok"]:
                out.append({k: v for k, v in row.items() if k != "text"}
                           | {"excluded": f"its recomposition fails the exact-byte check: {check['why']}"[:600]})
                continue
        row["authors"] = recorded_authors(settings, key, sha)
        out.append(row)
    return out


def recovered_body(text: str) -> str | None:
    """The editable solver text of composed bytes without editable source (an archived submission): the fixed
    framework text removed mechanically by the versioned wrapper table (fora.wrappers.recognize: fora's DEFAULT_HOOKS
    and one of engine.LOADERS, or the earlier pipeline's generate_cuts hook and the starter toolkit's DATA_LOADER, whose
    hook stays in the source), accepted only when exactly one known format frames the bytes, nothing is wrapped twice
    and composing the body again reproduces the exact bytes. Nothing of the solver is edited; C5 still runs and
    publishes the exact bytes (run.exact). None when the bytes are not a known composition."""
    return wrappers.source_of(text or "")


def historical_release(problem: Problem, settings, folder: Path, entry: dict, *, kit: Kit, formulation: Path | None,
                       python: str, log, workers: int, deadline: float | None, token: str | None, anchor: str | None,
                       why: str, extra_regression: list[Case] = (), a5_calls: int = 6,
                       regression_kits: list[tuple[str, Kit]] = (), decision: dict | None = None,
                       authors: list[str] | None = None, required_base: tuple | None = None,
                       kit_runs: tuple = ()) -> dict:
    """C5 of a historical winner's EXACT bytes (amendment section 5: a winner like any other), in its own folder:
    all public cases, the ONE required regression list (required_regressions: the registry's suite, `kit`'s,
    `regression_kits`' and `extra_regression`, deduplicated by content) and a fresh final suite bound to these bytes,
    natively and in Docker, A5's deterministic checks, then the independent approval by this context's A5 (the model
    opposite the bytes' authors, recovered from the registry's record: recorded_authors, or `authors`; authorship that
    cannot be established HOLDS before C5), then publication through the registry against `token` (the token the
    comparison saw; any change means a new comparison). `anchor`: the published version the comparison was won against
    (no second contest). `decision`: the comparison's decision record (qualifies a first release). `kit_runs`:
    Context.kit_runs of this step. Returns the C5 record (no objects)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    key = registry.key_of(problem, settings)
    found = {"models": list(authors), "sources": ["given"]} if authors else recorded_authors(settings, key, entry["sha256"])
    if not found["models"]:
        why_hold = (f"the authorship of {entry['sha256'][:12]} cannot be established from its registry record (no review "
                    "binding names the models that wrote it, no readable call record of its run): no independent "
                    "reviewer can be chosen, so its release holds")
        log(f"historical C5: {why_hold}")
        return {"passed": False, "outcome": "hold", "why": why_hold, "hold": [why_hold], "gate": [],
                "sha256": entry["sha256"], "authorship": found}
    families = {config.family(m) for m in found["models"]}
    cover = changes.recorded(settings, key, entry["sha256"]) if combined.enabled(settings) else None
    if cover is not None and not (cover.ok and cover.mixed and families <= set(cover.families)):
        cover = None  # nothing verified shows how both models wrote it: only an outside family can approve it
    if cover is None and independent_required(settings) and all(
            config.family(m) in families for m in settings.models("a5")):
        why_hold = (f"issue 23: no A5 model of this context {settings.models('a5')} is of another family than the "
                    f"authors {found['models']} of {entry['sha256'][:12]}, and an independent release approval is "
                    "required (a paired run, or [release] independent_review = \"require\"): it holds before C5")
        log(f"historical C5: {why_hold}")
        return {"passed": False, "outcome": "hold", "why": why_hold, "hold": [why_hold], "gate": [],
                "sha256": entry["sha256"], "authorship": found}
    (folder / "a5_private").mkdir(parents=True, exist_ok=True)
    (folder / KIT).write_text(json.dumps(kit.to_dict(), indent=2))
    seed_file = folder / "a5_private" / "state.json"
    if not seed_file.is_file():
        seed_file.write_text(json.dumps({"seed": int(digest(f"{folder}/{time.time()}"), 16) % 1_000_000}))
    if formulation is not None and Path(formulation).is_file():
        (folder / FORMULATION).write_text(Path(formulation).read_text())
    ctx = Context(run_dir=folder, settings=settings, python=python, workers=workers, log=log,
                  budget=Budget({"a5": int(a5_calls)}, rounds.capped(
                      rounds.declared(settings), max(deadline or 0.0, time.time() + 600))), kit_runs=kit_runs)
    state = load_state(folder) or new_state(problem.slug, folder.name)
    state["phase"] = "historical"
    run = _Run(problem, ctx, state)
    text, sha = entry["text"], entry["sha256"]
    cand = None
    parent = registry.record_dir(settings, registry.key_of(problem, settings), sha) / "parent" / "candidate.json"
    if parent.is_file():
        try:
            cand = Candidate.from_dict(json.loads(parent.read_text()))
        except (OSError, ValueError, TypeError):
            cand = None
    if cand is None:  # no editable source: the solver body recovered mechanically, else the bytes stand for themselves
        cand = Candidate(solver=recovered_body(text) or text, origin=entry.get("origin") or "historical",
                         method="historical version", parent=sha[:12])
    run.exact[cand.id] = text  # C5 runs and publishes these exact bytes, never a recomposition
    state["incumbent"] = run.entry(cand, verified=True, released=False, checkpoint="historical", why=why,
                                   historical=sha)
    save_state(folder, state)
    if anchor:
        run.anchor, run.comparison = ("published", None, anchor), {"winner": cand.id}
        run.decision, run.winner_why = {"outcome": selection.PROMOTE}, why
    run.pinned_token = token
    run.author_models = list(found["models"])
    run.accepted = cover
    run.qualification = decision
    meta = (registry.record(settings, key, sha) or {}).get("info") or {}
    run.origin = {"run": meta.get("run"), "provenance": meta.get("provenance") or {}}  # its own lineage, as recorded
    extra = [(f"extra-{k}", Kit(invariants=[], verifier="", tiny=[], stress=[], regression=[c]))
             for k, c in enumerate(extra_regression)]
    run.regression_kits = [*regression_kits, *extra]
    run.required_base = required_base  # the comparison's required list: its ids and contents (issue 07)
    result = run.release(grace=True)
    return {k: v for k, v in result.items() if not k.endswith("_obj")} | {"authorship": found}


# ---------------------------------------------------------------------------------------- public API


def _is_team(settings) -> bool:
    """Whether these settings are the team folder's of a combined run (docs/COMBINED.md)."""
    return settings.track == combined.TEAM and combined.enabled(settings)


def runner_of(problem: Problem, ctx: Context) -> _Run:
    """The coordinator of a phase: fora.team.Team in a combined run's team folder, else _Run."""
    if _is_team(ctx.settings):
        from fora.team import Team

        return Team(problem, ctx)
    return _Run(problem, ctx)


def baseline_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 1-6. Returns the state dict (also saved)."""
    return runner_of(problem, ctx).baseline_phase()


def improve_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 7-11, from the saved state of the baseline phase. Returns the state dict."""
    return runner_of(problem, ctx).improve_phase()


def rescue_phase(problem: Problem, ctx: Context) -> dict:
    """The guaranteed chain alone (decision 3), e.g. after the watchdog killed a hung phase: within [fallback]
    reserve_minutes from now, make sure the problem has a solver to submit. Returns the state."""
    run = _Run(problem, ctx)
    ctx.budget.deadline = run.within_round(time.time() + run.rescue_reserve)
    run.full = ctx.budget.deadline
    run.begin("rescue")
    try:
        why = run.needs_solver()
        if why is not None:
            run.rescue(f"rescue phase: {why}")
        else:
            run.event("fallback", "nothing to do", why="a solver is in place")
        return run.st
    finally:
        run.end()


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


CLOCK_RULE = ("a paired run's track ([run] deadline_at, set by fora.paired.track_sets): the problem's ONE declared "
              "budget is the authoritative limit in every phase and on every resume, an absolute deadline (wall clock: "
              "a pause between phases counts, nothing restarts it; [budget] compute_minutes neither shortens nor "
              "extends it); a standalone run: [budget] compute_minutes of phase time across its phases (state clock "
              "spent_s; the time between phases is not spent); a phase that ended without closing its clock (a "
              "crashed process) is counted up to its last recorded event before the next phase starts")


def close_open_phase(state: dict) -> float | None:
    """A phase whose process died without closing the clock (state clock phase_started still set, no _Run.end and no
    fora.run watchdog or interrupt record): its time is spent up to its last recorded event (state history; the
    downtime after it is not), recorded in clock "recovered". Returns the seconds added (None: nothing was open)."""
    clock = state.setdefault("clock", {})
    started = clock.get("phase_started")
    if not started:
        return None
    started = float(started)
    seen = [float(e["time"]) for e in state.get("history") or []
            if isinstance(e, dict) and isinstance(e.get("time"), (int, float)) and float(e["time"]) >= started]
    seconds = round(max([started, *seen]) - started, 1)
    clock["spent_s"] = round(float(clock.get("spent_s") or 0.0) + seconds, 1)
    clock["phase_started"] = None
    clock.setdefault("recovered", []).append({"time": _now(), "phase": state.get("phase"), "started": started,
                                              "seconds": seconds, "why": "the phase ended without closing its clock: "
                                              "counted up to its last recorded event"})
    return seconds


def phase_clock(state: dict, settings) -> dict:
    """The clock of the phase about to start (CLOCK_RULE), written into state "clock": "mode" ("paired" or
    "standalone"), "deadline" (absolute), "budget_s" (a standalone run's [budget] compute_minutes in seconds; None in a
    paired track, whose limit is "deadline_at"), "spent_s" (phase time so far, both modes)."""
    clock = state.setdefault("clock", {})
    clock.setdefault("spent_s", 0.0)
    close_open_phase(state)
    at = (settings.run or {}).get("deadline_at")
    if at:  # a paired run's track: the problem's one declared budget (fora.paired) is the limit, never clipped
        clock.update(mode="paired", budget_s=None, deadline_at=float(at), deadline=round(float(at), 3),
                     rule=CLOCK_RULE)
    else:
        budget_s = 60.0 * float(settings.budget.get("compute_minutes", 100))
        clock.update(mode="standalone", budget_s=budget_s, rule=CLOCK_RULE,
                     deadline=round(time.time() + max(0.0, budget_s - float(clock["spent_s"] or 0.0)), 3))
    return clock


def build_context(slug: str, phase: str, *, run_id: str | None = None, data: str | None = None,
                  python: str | None = None, sets: list[str] | None = None) -> tuple[Problem, Context]:
    settings = config.load(overrides=parse_sets(sets))
    if (settings.run or {}).get("paired") and not (settings.run or {}).get("paired_final"):
        from fora import paired  # plan task 8: a paired track's worker runs under the configuration frozen at launch

        settings = paired.worker_settings(settings, sets)
    data_dir = Path(data).resolve() if data else settings.data_dir
    problem = problem_loader.load(problem_dir(data_dir, slug))
    if run_id is None and phase in ("improve", "rescue"):
        run_id = latest_run(settings.runs_dir, problem.slug)
        if run_id is None:
            raise SystemExit(f"No baseline run of {problem.slug} under {settings.runs_dir}; pass --run-id")
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = settings.runs_dir / problem.slug / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(run_dir) or new_state(problem.slug, run_id)
    clock = phase_clock(state, settings)
    deadline = float(clock["deadline"])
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
                  workers=int(settings.run.get("workers", 2)),
                  kit_runs=combined.kit_folders(run_dir.parent) if _is_team(settings) else ())
    return problem, ctx


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.coordinator", description=__doc__.split("\n")[0])
    parser.add_argument("slug")
    parser.add_argument("--phase", choices=("baseline", "improve", "rescue"), default="baseline")
    parser.add_argument("--run-id")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    parser.add_argument("--python", help="the algorithm environment's interpreter")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args(argv)
    problem, ctx = build_context(args.slug, args.phase, run_id=args.run_id, data=args.data, python=args.python,
                                 sets=args.set)
    ctx.log(f"{args.phase} phase, run {ctx.run_dir.name}, {ctx.budget.remaining_s() / 60:.1f} min of budget left")
    phases = {"baseline": baseline_phase, "improve": improve_phase, "rescue": rescue_phase}
    state = phases[args.phase](problem, ctx)
    inc = state.get("incumbent") or {}
    ctx.log(f"done: status {state.get('status')}, incumbent {inc.get('id')} ({inc.get('origin')}), "
            f"released {bool(inc.get('released'))}"
            + (f", fallback ({state['fallback'].get('tier')}): {state['fallback'].get('sha256') or '-'}"
               if (state.get("fallback") or {}).get("tier") else "")
            + (f", open issues: {state['unresolved']}" if state.get("unresolved") else ""))


if __name__ == "__main__":
    main()
