"""Shared records. Standard library only: imported by the framework (Python 3.14), the OpenEvolve
workers (Python 3.12) and helper scripts run in the algorithm environment.

Owner: lead. Change only by agreement; every agent codes against these.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------------------------- cases

PUBLIC = "public"  # official public instances: compatibility, feasibility, repeatable comparison
TINY = "tiny"  # A5's hand-checkable cases with expected outcomes
TRAIN = "train"  # synthetic training cases: feedback for A3 and A4
VALIDATION = "validation"  # synthetic: compare shortlisted candidates (coordinator and A5)
ADV_VALIDATION = "adversarial_validation"  # A5's independently built hard cases with verified witnesses: 30% of the promotion score (amendment section 3)
STRESS = "stress"  # A5's held-out stress cases: never shown to search or shared memory
REGRESSION = "regression"  # disclosed failures kept as permanent tests
KINDS = (PUBLIC, TINY, TRAIN, VALIDATION, STRESS, REGRESSION)


@dataclass(frozen=True)
class Case:
    name: str
    path: str  # instance JSON
    time_limit: int  # seconds
    kind: str = PUBLIC
    reference: float | None = None  # a fixed comparison objective (never an official reference)
    expected: dict | None = None  # TINY/REGRESSION: {"feasible": bool|None, "objective": float|None, "why": str}

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Case":
        return Case(**d)


@dataclass(frozen=True)
class Problem:
    slug: str
    name: str
    direction: str  # "minimize" | "maximize"
    statement: str
    instance_schema: str
    solution_schema: str
    solution_json_schema: str
    checker: str | None  # published feasibility_check.py, or None (Stage 2)
    public: tuple[Case, ...]
    root: str  # the problem folder

    @property
    def time_limits(self) -> list[int]:
        return sorted({c.time_limit for c in self.public})

    def spec_text(self) -> str:
        """Everything a fresh agent may know about the problem: statement, schemas, direction, limits.
        This is A5's whole initial context."""
        return (
            f"# Problem {self.slug}: {self.name}\n"
            f"Optimization direction: {self.direction}\n"
            f"Time limit per instance (seconds): {self.time_limits}\n"
            "Runtime: Python 3.14, 2 vCPU, 4 GB memory, no network. Allowed packages: numpy, scipy, pandas, "
            "networkx, ortools, pulp, highspy, pyomo and the standard library. No commercial solvers.\n\n"
            f"## Statement\n{self.statement.strip()}\n\n"
            f"## Instance schema\n{self.instance_schema.strip()}\n\n"
            f"## Solution schema\n{self.solution_schema.strip()}\n"
        )


# -------------------------------------------------------------------------------------------- results

# Engine statuses. Only "ok" is feasible.
OK, CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE, INFEASIBLE, CHECKER_ERROR = (
    "ok", "crash", "timeout", "memory", "no_output", "invalid_json", "too_large", "infeasible", "checker_error",
)
# The host was suspended during every attempt of the run (fora.engine reruns a run that slept): the outcome
# says nothing about the solver. Never a failure, a timeout or a defect; excluded from quality and time share.
HOST_SLEPT = "host_slept"


@dataclass
class RunResult:
    case: str
    kind: str
    status: str
    message: str
    objective: float | None  # recomputed by the published checker, else by A5's verifiers (fora.recompute)
    claimed: float | None  # objective_value the solution reported
    seconds: float
    limit: int
    solution: str | None = None  # kept solution.json, if any
    log: str = ""  # tail of stdout+stderr
    peak_mb: float | None = None
    checked: bool = False  # the published checker ran
    slept: float = 0.0  # seconds the host was suspended during the discarded attempts and this one
    attempts: int = 1  # runs made (a run during which the host slept is repeated, see fora.engine)
    # Termination and output evidence (issues 04/19/20: the solver's outcome, kept apart from the checker's):
    exit_code: int | None = None  # the solver process's exit code (None: ended by a signal, or not run)
    signal: int | None = None  # the signal that ended it (the engine's kill at the time limit is SIGKILL)
    output_bytes: int | None = None  # size of the solution file it wrote (None: no file)
    output_sha256: str | None = None  # SHA-256 of that file's exact bytes
    first_feasible_s: float | None = None  # solver-reported seconds to its first validated complete answer
    # The published checker's own resources on this answer, monitored apart from the solver's (plan task 3; None:
    # not run, or no reading: unknown, never 0). A checker stopped at its memory limit gives CHECKER_ERROR.
    checker_seconds: float | None = None
    checker_mb: float | None = None
    verifier_count: int = 0  # distinct A5 verifiers that agreed when no checker was published

    @property
    def ok(self) -> bool:
        return self.status == OK

    @property
    def measured(self) -> bool:
        """False when the host slept through every attempt, or when the published checker could not judge the answer
        (CHECKER_ERROR: it timed out, crashed or was unavailable): the row is evidence of nothing about the solver
        (held or retried, never a failure). The one classification every consumer reads (fora.selection.measured,
        fora.release recheck/replay/post_check, fora.failures, fora.fallback)."""
        return self.status not in (HOST_SLEPT, CHECKER_ERROR)

    def to_dict(self) -> dict:
        return asdict(self)


def score(value: float, reference: float, direction: str) -> float:
    """The official instance score (white paper eq. 1), capped at 2."""
    if value == reference:
        return 1.0
    maximize = direction == "maximize"
    if value == 0 or reference == 0 or (value < 0) != (reference < 0):
        return 2.0 if (value > reference) == maximize else 0.0
    return min(2.0, value / reference if maximize == (reference > 0) else reference / value)


def better(a: float, b: float | None, direction: str) -> bool:
    """a strictly better than b (None counts as worst)."""
    if b is None:
        return True
    return a > b if direction == "maximize" else a < b


@dataclass
class Report:
    results: list[RunResult]

    def of(self, *kinds: str) -> list[RunResult]:
        return [r for r in self.results if not kinds or r.kind in kinds]

    def all_ok(self, *kinds: str) -> bool:
        rows = self.of(*kinds)
        return bool(rows) and all(r.ok for r in rows)

    @property
    def feasible(self) -> int:
        return sum(r.ok for r in self.results)

    def quality(self, direction: str, references: dict[str, float], *kinds: str) -> float:
        """Mean official score against fixed references; a failure scores 0. A feasible case without a
        reference scores 1. Rows that are not measurements (host sleep, a checker error) are left out."""
        rows = [r for r in self.of(*kinds) if r.measured]
        if not rows:
            return 0.0
        total = 0.0
        for r in rows:
            if r.ok and r.objective is not None:
                ref = references.get(r.case)
                total += 1.0 if ref is None else score(r.objective, ref, direction)
        return total / len(rows)

    def time_share(self, *kinds: str) -> float:
        """Mean min(t/T, 1); a failure counts 1 (white paper eq. 4). Rows that are not measurements are left out."""
        rows = [r for r in self.of(*kinds) if r.measured]
        return sum(min(r.seconds / r.limit, 1.0) if r.ok else 1.0 for r in rows) / len(rows) if rows else 1.0

    def objectives(self) -> dict[str, float]:
        return {r.case: r.objective for r in self.results if r.ok and r.objective is not None}

    def summary(self) -> str:
        return "; ".join(
            f"{r.case}[{r.kind}] " + (f"ok {r.objective:.10g} in {r.seconds:.1f}/{r.limit}s" if r.ok else f"{r.status}: {r.message[:160]}")
            for r in self.results
        )

    def to_dict(self) -> dict:
        return {"results": [r.to_dict() for r in self.results]}

    @staticmethod
    def from_dict(d: dict) -> "Report":
        return Report([RunResult(**r) for r in d["results"]])


# ------------------------------------------------------------------------------------- A1 formulation


@dataclass
class Requirement:
    id: str  # "R1", "R2", ... stable across revisions
    text: str  # the hard requirement in the challenge's own terms
    kind: str  # "constraint" | "domain" | "objective" | "output"


@dataclass
class Method:
    name: str
    family: str  # "constructive" | "mip" | "cp-sat" | "local-search" | "matheuristic" | "exact" | "dp" | ...
    plan: str  # what A2 should build
    applies: str  # Q1: does it apply to this variant?
    resources: str  # Q2: fits 2 vCPU / 4 GB / the time limit with open-source tools?
    reproducible: str  # Q3: sources and missing details
    experiment: str  # Q4: hypothesis, baseline, success measure, abandon rule
    uses_mip: bool = False
    rank: int = 0  # 1 = build first
    sources: list[str] = field(default_factory=list)  # literature dossier ids it follows (L1, ...); [] = own design
    feasibility: str = ""  # feasibility-first strategy: the construction that honours every hard constraint family
    anytime: str = ""  # time budget and anytime behaviour: an answer at ANY size by the contract deadline, then improvement
    # Plan task 10: the optional strategy plan its search follows (fora.strategy.parse_plan; [strategy] in fora.toml).
    # {} = no plan: the legacy form, never serialized (Formulation.to_dict), so legacy records round-trip unchanged.
    strategy: dict = field(default_factory=dict, repr=False)


@dataclass
class Formulation:
    version: int
    author: str  # "A1" (original) or "A4" (reformulation)
    problem_class: str
    sets: str
    parameters: str
    variables: str  # with domains
    objective: str
    constraints: str  # each tagged with the requirement ids it enforces
    output_reconstruction: str
    requirements: list[Requirement]
    model_kind: str  # "exact" | "relaxation" | "restriction"
    methods: list[Method]  # ranked portfolio: fast constructive, MP baseline, specialized improvement
    cut_families: list[str] = field(default_factory=list)  # known valid inequality families (seed A4)
    variant_differences: list[str] = field(default_factory=list)  # paper vs challenge; follow the challenge
    literature: list[dict] = field(default_factory=list)  # {"title","year","url","relevance"}
    notes: str = ""

    def text(self) -> str:
        reqs = "\n".join(f"- {r.id} [{r.kind}] {r.text}" for r in self.requirements)
        methods = "\n".join(
            f"{m.rank}. {m.name} ({m.family}{', MIP' if m.uses_mip else ''}): {m.plan}"
            + (f"\n   Feasibility first: {m.feasibility}" if getattr(m, "feasibility", "") else "")
            + (f"\n   Time budget and anytime: {m.anytime}" if getattr(m, "anytime", "") else "")
            for m in sorted(self.methods, key=lambda m: m.rank)
        )
        return (
            f"## Formulation v{self.version} by {self.author} ({self.model_kind}); class: {self.problem_class}\n"
            f"### Requirements\n{reqs}\n### Sets\n{self.sets}\n### Parameters\n{self.parameters}\n"
            f"### Variables and domains\n{self.variables}\n### Objective\n{self.objective}\n"
            f"### Constraints\n{self.constraints}\n### Output reconstruction\n{self.output_reconstruction}\n"
            f"### Methods (ranked)\n{methods}\n"
            + (f"### Known valid inequality families\n" + "\n".join(f"- {c}" for c in self.cut_families) + "\n" if self.cut_families else "")
            + (f"### Variant differences\n" + "\n".join(f"- {d}" for d in self.variant_differences) + "\n" if self.variant_differences else "")
        )

    def to_dict(self) -> dict:
        data = asdict(self)
        for method in data["methods"]:  # a method without a strategy plan serializes exactly as before plan task 10
            if not method.get("strategy"):
                method.pop("strategy", None)
        return data

    @staticmethod
    def from_dict(d: dict) -> "Formulation":
        """A saved formulation; a legacy record (no "strategy" on its methods) loads with empty plans."""
        d = dict(d)
        d["requirements"] = [Requirement(**r) for r in d["requirements"]]
        d["methods"] = [Method(**m) for m in d["methods"]]
        return Formulation(**d)


# ----------------------------------------------------------------------------------------- candidates


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


@dataclass
class Candidate:
    """A solver body (defines solve(instance, time_limit_s)) plus an optional A4 strengthening module.
    engine.compose(solver, strengthening) is the exact solve.py that runs."""

    solver: str
    origin: str  # "A2" | "A3" | "A2+A4" (integration) | ...
    method: str = ""
    parent: str | None = None  # parent candidate id
    strengthening: str | None = None  # A4 module defining separate(instance, point, round_index)
    mapping: dict[str, str] = field(default_factory=dict)  # requirement id -> component (A2)
    uses_mip: bool = False
    exports_model: bool = False  # defines export_model() and to_variables() (A4 compatibility)
    formulation_version: int = 0
    metrics: dict = field(default_factory=dict)
    notes: str = ""

    @property
    def id(self) -> str:
        return digest(self.solver + "\x00" + (self.strengthening or ""))

    def to_dict(self) -> dict:
        return asdict(self) | {"id": self.id}

    @staticmethod
    def from_dict(d: dict) -> "Candidate":
        d = {k: v for k, v in d.items() if k != "id"}
        return Candidate(**d)


# --------------------------------------------------------------------------------------- A5 reviews

PASS, REVISE, HOLD = "PASS", "REVISE", "HOLD"


@dataclass
class Finding:
    observation: str  # direct observation (evidence)
    owner: str  # "A1" | "A2" | "A3" | "A4" | "A5" | "engine"
    severity: str = "major"  # "critical" | "major" | "minor"
    requirement: str | None = None  # affected requirement id
    hypothesis: str | None = None  # suspected cause, kept apart from the observation
    witness: str | None = None  # path of the smallest reproducible witness (instance / solution)
    retest: str | None = None
    confirmed: bool = True


@dataclass
class Review:
    """The minimum review record (architecture section 8)."""

    checkpoint: str  # "C0".."C5"
    decision: str  # PASS | REVISE | HOLD
    subject: str  # formulation version or candidate id
    findings: list[Finding] = field(default_factory=list)
    feedback: dict[str, str] = field(default_factory=dict)  # owner -> separate action for that owner
    untested: list[str] = field(default_factory=list)  # untested assumptions (required on PASS)
    evidence: dict = field(default_factory=dict)  # versions, cases, seeds, limits, expected vs observed

    def owners(self) -> set[str]:
        return {f.owner for f in self.findings if f.confirmed} | set(self.feedback)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Review":
        d = dict(d)
        d["findings"] = [Finding(**f) for f in d.get("findings", [])]
        return Review(**d)


@dataclass
class Kit:
    """A5's independent material, written from the specification alone (before seeing A1's model or A2's
    code). Stored under <run>/a5_private/. Stress cases never leave A5 and the coordinator's gate."""

    invariants: list[str]  # required invariants, each tagged with a short id like "I1"
    verifier: str  # A5's own verify(instance, solution) -> {"feasible","objective","violations"} source
    tiny: list[Case]  # kind TINY, with expected outcomes
    stress: list[Case]  # kind STRESS (private)
    regression: list[Case] = field(default_factory=list)  # kind REGRESSION (disclosed failures)
    generator: str = ""  # A5's private stress generator source
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Kit":
        d = dict(d)
        for k in ("tiny", "stress", "regression"):
            d[k] = [Case(**c) for c in d.get(k, [])]
        return Kit(**d)


# ------------------------------------------------------------------------------------------- A4 output


def _proved(row) -> bool:
    """An admission row approved by a reviewed general proof (fora.coordinator._proof_of; issue 15)."""
    proof = row.get("proof") if isinstance(row, dict) else None
    return (isinstance(proof, dict) and row.get("status") == "proved" and proof.get("accepted") is True
            and proof.get("verdict") == "sound" and proof.get("covered") is True and not proof.get("gaps"))


CUT_GAPS = ("open", "unchecked", "unmapped", "malformed")  # cut_validator.py: cuts without a definitive verdict


def cut_check_gaps(counts) -> list[str]:
    """Why one instance's validator counts for a family (cut_validator.py; a4_research.certify's `checks`) leave a
    generated cut not fully checked: open (skipped for time or no certificate within its limit), unchecked, unmapped or
    malformed cuts, or counts that are missing, unreadable or do not show every distinct cut certified and checked.
    [] = fully checked. Fails closed."""
    if not isinstance(counts, dict):
        return ["no counts"]
    numbers = {k: counts.get(k) for k in ("distinct", "checked", "certified", *CUT_GAPS)}
    unreadable = [k for k, v in numbers.items() if not isinstance(v, int) or isinstance(v, bool) or v < 0]
    if unreadable:
        return [f"counts missing or unreadable: {', '.join(unreadable)}"]
    gaps = [f"{numbers[k]} {k}" for k in CUT_GAPS if numbers[k]]
    if not gaps and not numbers["certified"] == numbers["checked"] == numbers["distinct"]:
        gaps.append(f"{numbers['checked']} of {numbers['distinct']} distinct cut(s) checked, {numbers['certified']} "
                    "certified")
    return gaps


def cut_run_inconclusive(result) -> str:
    """Plan task 12: why one cut-validator output (cut_validator.py) is evidence of nothing: separate() raised, or the
    validator itself failed, before any family produced a cut on that instance (zero families checked). "" when the
    output is evidence: a refutation, cuts that were generated and checked, or a clean run that produced no cut. Both
    a4_research.certify (the family becomes "inconclusive") and the search's evaluator (fitness 0) read it."""
    if not isinstance(result, dict) or not (result.get("separate_errors") or result.get("error")):
        return ""
    families = result.get("families") or {}
    if isinstance(families, dict) and any(
            isinstance(info, dict) and any(info.get(k) for k in ("cuts", "distinct", "refuted", "violated_known",
                                                                 "unmapped", "malformed"))
            for info in families.values()):
        return ""
    if result.get("separate_errors"):
        return "separate() raised before any cut was generated: zero families checked"
    return f"the validator failed before any family was checked ({str(result.get('error'))[:200]})"


def fully_checked(row) -> bool:
    """An admission row whose recorded checks left no generated cut without a definitive verdict (no `incomplete`
    note; every instance's counts clean). Missing or unreadable checks fail closed."""
    if not isinstance(row, dict) or row.get("incomplete"):
        return False
    checks = row.get("checks")
    instances = checks.get("instances") if isinstance(checks, dict) else None
    return isinstance(instances, dict) and not any(cut_check_gaps(c) for c in instances.values())


@dataclass
class Strengthening:
    code: str  # module defining separate(instance, point, round_index) -> list of cuts
    families: list[str]
    arguments: dict[str, str]  # family -> A4's validity argument
    metrics: dict = field(default_factory=dict)  # search fitness and proxy measures
    admission: dict = field(default_factory=dict)  # family -> {"status": "refuted"|"incomplete"|"open"|"proved",
    #                                                "checks", "certificates", "proof", "undeclared", ...}

    def admitted(self) -> bool:
        """Every family is "proved": A5 accepted a general proof whose assumptions hold here (C4). Validator checks and
        per-instance certificates are evidence about the cuts they saw, never an approval (issue 15). Also issue 15: a
        family in the admission record that the module did not declare (refuted or not) rejects the module, and a
        "proved" row counts only with its reviewed proof: accepted, A5's explicit verdict "sound", its assumptions
        covered and no gaps (a PASS without that verdict is not a proof). A family whose recorded checks left a
        generated cut open (skipped for time) or unchecked, or that has no readable checks, is not fully checked and is
        never admitted, proof or not (cut_check_gaps)."""
        if not self.families or any(f not in self.families for f in self.admission):
            return False
        return all(_proved(self.admission.get(f)) and fully_checked(self.admission.get(f)) for f in self.families)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------------- budget, context


class BudgetExceeded(RuntimeError):
    """A role has no model calls left, or the problem's wall-clock budget is spent."""


class Budget:
    """Separate limits for model calls (per role), compute time (deadline) and repairs (callers)."""

    def __init__(self, calls: dict[str, int], deadline: float | None = None):
        self.calls = dict(calls)
        self.used: dict[str, int] = {}
        self.deadline = deadline
        self._lock = threading.Lock()

    def charge(self, role: str) -> None:
        base = role.split(":")[0]
        with self._lock:
            if self.deadline is not None and time.time() > self.deadline:
                raise BudgetExceeded("wall-clock budget spent")
            limit = self.calls.get(base)
            if limit is not None and self.used.get(base, 0) >= limit:
                raise BudgetExceeded(f"{base}: {limit} model calls used")
            self.used[base] = self.used.get(base, 0) + 1

    def add(self, role: str, n: int) -> None:
        """Record `n` calls already made elsewhere (e.g. inside an OpenEvolve worker)."""
        base = role.split(":")[0]
        with self._lock:
            self.used[base] = self.used.get(base, 0) + max(0, int(n))

    def refund(self, role: str) -> None:
        """Give back one charged call (a request the provider never answered: fora.tasks decides and records it)."""
        base = role.split(":")[0]
        with self._lock:
            self.used[base] = max(0, self.used.get(base, 0) - 1)

    def left(self, role: str) -> int:
        base = role.split(":")[0]
        limit = self.calls.get(base)
        return 10**9 if limit is None else max(0, limit - self.used.get(base, 0))

    def remaining_s(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - time.time()


@dataclass
class Context:
    """What every agent function receives. Framework processes only (not the OpenEvolve workers)."""

    run_dir: Path  # runs/<slug>/<run id>/
    settings: Any  # fora.config.Settings
    python: str  # the algorithm environment's interpreter (runs candidates, checkers, A5 scripts)
    budget: Budget
    memory: Any = None  # fora.memory.Memory
    log: Callable[[str], None] = print
    workers: int = 2  # concurrent case runs
    kit_runs: tuple = ()  # run folders whose A5 kits judge without a published checker (fora.recompute); () = own
    evaluator: Path | None = None  # the folder holding a5_private/ when run_dir must not (a combined run's team)
    experience: dict | None = None  # combined authors only, frozen with the run's pin (fora.experience)

    @property
    def private_root(self) -> Path:
        """The folder whose a5_private/ keeps the evaluator's material of this run: run_dir unless `evaluator` is set."""
        return self.evaluator or self.run_dir

    @property
    def record(self) -> Path:
        return self.run_dir / "calls.jsonl"

    def ask(self, role: str, messages: list[dict], **kw) -> str:
        """One model call for `role` ("a1", "a5:verifier", ...): charges the budget, tries the role's models
        in order and records the call. Returns the reply text."""
        from fora import llm  # local import: llm is not needed by the Python 3.12 workers' imports of types

        self.budget.charge(role)
        base = role.split(":")[0]
        kw.setdefault("deadline", self.budget.deadline)  # a slow endpoint cannot hold the problem past its budget
        if base == "a2":
            kw.setdefault("whole", True)  # A2's reply is a program: one cut at the output cap is asked again
        try:
            reply, _model = llm.chat(
                role, messages, models=self.settings.models(base), record=self.record,
                reasoning=self.settings.reasoning, **kw,
            )
        except llm.LLMError as error:
            if self.budget.remaining_s() <= 0:
                raise BudgetExceeded(f"wall-clock budget spent during a {base} model call: {error}") from error
            raise
        return reply

    def save(self, name: str, data: Any) -> Path:
        """Write a JSON record under the run folder."""
        path = self.run_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2, default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o)))
        return path
