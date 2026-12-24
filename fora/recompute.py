"""The independent objective: who judges an answer when no checker is published (Stage 2: Problem.checker None).

The rule. A solver's own objective_value never establishes its score. Without a published checker an answer is judged
by A5's verifiers, each written from the specification alone in its own session, and only the value they recompute
from the decisions is ranked, kept as a reference or used as a search fitness:
  1. every required verifier must accept the decisions and all must recompute the same objective (relative tolerance
     1e-6, fora.agents.a5_checker). Two are required where two kits exist (one per model family: a paired run's final
     step, any run that declares both in Context.kit_runs), one where a run has a single kit; the row's message says
     when it rests on one verifier;
  2. all reject: INFEASIBLE, the solver's failure;
  3. accepted, but the reported objective_value differs from the recomputed one: INFEASIBLE. The white
     paper says so and the eight published checkers at hand (data/problems/*/checker) do so: they reject the answer
     although its decisions are feasible, within tolerances from equality to 0.1 %. A5's reviews already call a 1e-6
     difference a defect, so that tolerance is kept;
  4. anything else (they disagree, one crashes, gives no verdict, is missing or is defective) is CHECKER_ERROR: a
     missing measurement, which holds a decision and scores 0 in a search. Never a pass, never "infeasible".

A verifier is examined before its verdict counts (examine), on its own kit's enumerated tiny cases: it must recompute
the known optimum, reject malformed decisions, and return the recomputed value when the reported one is wrong. A
disagreement is diagnosed without a model or a person (diagnose): a verifier with no verdict runs once more; one that
fails the other kit's enumerated case, where its OWN kit's enumeration confirms the other's optimum, is defective. The
finding names the verifier to repair; the row still holds, since fewer than the required number of verifiers agree.

Judge is passed where a published checker's path goes (`checker=` of fora.engine.evaluate, fora.evidence.Store and
fora.docker_gate.recheck); checker_for returns the published path itself when there is one, so nothing changes then.
The verifiers' code stays private to A5: it runs in a helper process, a message carries the violations it lists and
never its source or a traceback, and a search's job names only the kits' run folders (job_entry).
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from fora import engine
from fora.types import CHECKER_ERROR, INFEASIBLE, OK, BudgetExceeded, Case, Context, Kit, Problem, RunResult

VERSION = 2  # negative probes require verdicts, and every distinct verifier must be counted
PAIR = 2  # verifiers that must agree where two kits exist
EXAMPLE_SECONDS = 10  # per verifier run on a tiny case (enumerable in 5 s by contract)
UNSETTLED = "No independent verdict"  # how the message of every row the verifiers could not settle starts
REJECTED = "Infeasible (by "  # and of every row they rejected

_examined: dict[str, str] = {}  # examine()'s findings of this process, by the kit's digest
_examining = threading.Lock()


@dataclass(frozen=True)
class Verifier:
    """One A5 kit and the run folder that holds it (<run>/a5_private/)."""

    run: Path
    kit: Kit

    @property
    def name(self) -> str:
        return self.run.name

    @property
    def digest(self) -> str:
        """Of the code and of what it is examined on: each example's name, optimum, input and solution."""
        known = [(c.name, c.expected["objective"], engine._file_digest(Path(c.path)),
                  engine._file_digest(Path(c.expected["solution"]))) for c in examples(self.kit)]
        return hashlib.sha256(json.dumps([VERSION, self.kit.verifier, known]).encode()).hexdigest()


def examples(kit: Kit) -> list[Case]:
    """The kit's enumerated tiny cases with a known optimum and its solution (those A5 could not settle have none)."""
    return [c for c in kit.tiny if (c.expected or {}).get("feasible") is True
            and _numeric(c.expected.get("objective")) and Path(str(c.expected.get("solution"))).is_file()]


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _a5():
    """A5's helpers, imported late: a5_checker imports fora.instances, which imports this module."""
    from fora.agents import a5_checker

    return a5_checker


def _run(python: str, verifier: Verifier, jobs: list[tuple[str, str, str]], seconds: float) -> dict[str, dict]:
    """The verifier on (key, instance, solution) jobs. A feasible verdict without a value is no verdict."""
    verdicts = _a5()._verify_many(SimpleNamespace(python=python, run_dir=verifier.run), verifier.kit.verifier, jobs,
                                  seconds=seconds)
    return {key: v | {"error": "no objective"} if v.get("feasible") is True and v.get("objective") is None else v
            for key, v in verdicts.items()}


def _solves(verdict: dict, case: Case) -> bool:
    return (not verdict.get("error") and verdict["feasible"] is True
            and _a5()._close(verdict["objective"], case.expected["objective"]))


def examine(python: str, verifier: Verifier) -> str:
    """Why the verifier is defective on its kit's enumerated cases, "" when it is not (or has none to be examined on).
    Per case: the optimal solution; the same decisions with a wrong objective_value (the reported value must not
    become the recomputed one); every decision field replaced by a value of the wrong type (never feasible)."""
    with _examining:
        if verifier.digest not in _examined:
            _examined[verifier.digest] = _examine(python, verifier)
        return _examined[verifier.digest]


def _examine(python: str, verifier: Verifier) -> str:
    cases = examples(verifier.kit)
    with tempfile.TemporaryDirectory(prefix="fora-examine-") as scratch:
        jobs = []
        for k, case in enumerate(cases):
            try:
                answer = json.loads(Path(case.expected["solution"]).read_text())
            except (OSError, ValueError):
                answer = None
            if not isinstance(answer, dict):
                return f"the enumerated solution of the tiny case {case.name} is unreadable"
            known = case.expected["objective"]
            wrong = answer | {"objective_value": known + max(1.0, abs(known))}
            malformed = {f: v if f == "objective_value" else (-1 if isinstance(v, str) else "malformed")
                         for f, v in answer.items()}
            for probe, data in (("known", answer), ("claim", wrong), ("malformed", malformed)):
                path = Path(scratch) / f"{k}-{probe}.json"
                path.write_text(json.dumps(data))
                jobs.append((f"{k}-{probe}", case.path, str(path)))
        verdicts = _run(python, verifier, jobs, EXAMPLE_SECONDS)
    for k, case in enumerate(cases):
        if not _solves(verdicts[f"{k}-known"], case):
            return f"it does not recompute the enumerated optimum of the tiny case {case.name}"
        claim = verdicts[f"{k}-claim"]
        if claim.get("error") or not isinstance(claim.get("feasible"), bool):
            return f"it gives no verdict on a wrong reported objective on {case.name}"
        if claim["feasible"] is True and not _solves(claim, case):
            return f"it takes the reported objective for the recomputed one on {case.name}"
        malformed = verdicts[f"{k}-malformed"]
        if malformed.get("error") or not isinstance(malformed.get("feasible"), bool):
            return f"it gives no verdict on malformed decisions on {case.name}"
        if malformed["feasible"] is True:
            return f"it accepts malformed decisions on {case.name}"
    return ""


def diagnose(python: str, verifier: Verifier, others: list[Verifier]) -> str:
    """Why a disagreement is this verifier's defect, "" when that is not established: it fails an enumerated case of
    another kit whose optimum its own kit's enumeration confirms."""
    a5 = _a5()
    module = verifier.run / "a5_private" / "tiny.py"
    for other in others:
        cases = {c.name: c for c in examples(other.kit)}
        verdicts = _run(python, verifier, [(n, c.path, c.expected["solution"]) for n, c in cases.items()],
                        EXAMPLE_SECONDS)
        for name in (n for n in cases if module.is_file() and not _solves(verdicts[n], cases[n])):
            with tempfile.TemporaryDirectory(prefix="fora-exact-") as scratch:
                exact = a5._brute(SimpleNamespace(python=python), module, cases[name].path,
                                  Path(scratch) / "x.solution.json")
            if not exact.get("error") and _numeric(exact.get("objective")) \
                    and a5._close(exact["objective"], cases[name].expected["objective"]):
                return f"it fails {other.name}'s tiny case {name}, whose optimum its own enumeration confirms"
    return ""


def rejected(row: RunResult) -> bool:
    """The independent verifiers, not a published checker, rejected this answer (its decisions or its claim)."""
    return row.status == INFEASIBLE and row.message.startswith(REJECTED)


class Judge:
    """The judge of a problem without a published checker: called as fora.engine.judge calls a checker. `runs`: the
    run folders whose A5 kits judge, read at each use (a kit may still be in preparation, or be corrected);
    `required`: how many distinct verifiers must agree (default: one per run, at most PAIR)."""

    def __init__(self, python: str, runs, required: int | None = None):
        self.python = python
        self.runs = [Path(r).resolve() for r in runs]
        self.required = max(1, min(PAIR, len(self.runs)) if required is None else int(required))
        self._found: dict[tuple, dict[Path, str]] = {}  # diagnose()'s findings by run and digest
        self._diagnosing = threading.Lock()

    def verifiers(self) -> list[Verifier]:
        """The kits' verifiers; the same code twice is one verifier, not two that agree."""
        found: dict[str, Verifier] = {}
        for run in self.runs:
            kit = _a5().load_kit(run)
            if kit is not None and kit.verifier.strip():
                found.setdefault(kit.verifier, Verifier(run, kit))
        return list(found.values())

    def version(self) -> str:
        """What the verdicts depend on (fora.evidence keys stored results on it)."""
        return hashlib.sha256(json.dumps([self.required, sorted(v.digest for v in self.verifiers())]).encode()).hexdigest()

    def __call__(self, instance: str, solution: Path, claimed: float | None, *, deadline: float | None = None) -> dict:
        """The verdict on one answer, in the shape of fora.engine.check_measured."""
        start = time.monotonic()
        verifiers = self.verifiers()
        if len(verifiers) < self.required:
            status, message, value = CHECKER_ERROR, f"{UNSETTLED}: {len(verifiers)} of {self.required} independent " \
                                                    "verifier(s) available.", None
        else:
            with engine.heavy_check(instance):
                status, message, value = self._settle(verifiers, str(instance), str(solution), claimed, deadline)
        return {"status": status, "message": message, "objective": value,
                "verifier_count": len(verifiers) if status in (OK, INFEASIBLE) else 0,
                "seconds": round(time.monotonic() - start, 3), "peak_mb": None}

    def _verdict(self, verifier: Verifier, instance: str, solution: str, deadline: float | None) -> dict:
        full = _a5().VERIFY_SECONDS
        for _ in range(2):  # a verifier that gives no verdict runs once more
            seconds = engine._remaining(full, deadline)
            verdict = _run(self.python, verifier, [("answer", instance, solution)], seconds)["answer"]
            if not verdict.get("error"):
                return verdict
            if seconds < full:
                raise BudgetExceeded("evaluation deadline reached during the independent verification")
        return verdict

    def _settle(self, verifiers: list[Verifier], instance: str, solution: str, claimed: float | None,
                deadline: float | None) -> tuple[str, str, float | None]:
        # Different runs can use the same folder name. Only the resolved paths identify the voters.
        defects = {v.run: why for v in verifiers if (why := examine(self.python, v))}
        verdicts = {v.run: self._verdict(v, instance, solution, deadline) for v in verifiers if v.run not in defects}
        silent = sorted(n for n, verdict in verdicts.items() if verdict.get("error"))
        given = [verdict for n, verdict in verdicts.items() if n not in silent]
        if defects or silent or not _agree(given):
            if not defects and not silent:
                defects = self._disagreement(verifiers)
            why = [f"{n.name}'s verifier is defective: {text}" for n, text in sorted(defects.items())] + \
                  [f"{n.name}'s verifier gave no verdict" for n in silent]
            return CHECKER_ERROR, f"{UNSETTLED}: " + ("; ".join(why) or "the independent verifiers disagree, and their "
                                                      "tiny cases do not show which one is wrong") + ".", None
        by = "one independent verifier" if len(given) == 1 else f"{len(given)} independent verifiers"
        if given[0]["feasible"] is not True:
            listed = "; ".join(given[0]["violations"]) or "no violations listed"
            return INFEASIBLE, f"{REJECTED}{by}): {listed}", None
        value = given[0]["objective"]
        if claimed is None or not _a5()._close(claimed, value):
            return INFEASIBLE, (f"{REJECTED}{by}): objective consistency violated: reported objective_value="
                                f"{claimed} differs from the value recomputed from the decisions={value}"), None
        return OK, f"feasible; objective recomputed by {by}", float(value)

    def _disagreement(self, verifiers: list[Verifier]) -> dict[Path, str]:
        with self._diagnosing:
            key = tuple((v.run, v.digest) for v in verifiers)
            if key not in self._found:
                self._found[key] = {v.run: why for v in verifiers
                                    if (why := diagnose(self.python, v, [o for o in verifiers if o is not v]))}
            return self._found[key]


def _agree(verdicts: list[dict]) -> bool:
    """The same feasibility and, when feasible, the same recomputed objective."""
    if len({v["feasible"] for v in verdicts}) != 1:
        return False
    return verdicts[0]["feasible"] is False or \
        all(_a5()._close(verdicts[0]["objective"], v["objective"]) for v in verdicts[1:])


# ------------------------------------------------------------------------------- what the callers pass as `checker`


def checker_for(problem: Problem, ctx: Context) -> str | Judge:
    """The published checker's path, or the judge of this context: the kits of ctx.kit_runs, else the run's own."""
    return problem.checker or _judge(ctx)


def _judge(ctx: Context) -> Judge:
    return Judge(ctx.python, ctx.kit_runs or [ctx.run_dir])


def latest(settings, problem: Problem, python: str) -> str | Judge:
    """checker_for outside a run (a rollback's or a pinned incumbent's recheck, a replay of recorded bytes): the
    published checker, or the kits of the problem's newest run that has any (a run's own, or its tracks'). Once the
    problem has a combined run two verifiers are always required, and the newest run with a complete pair gives them (a
    combined run's only when both are sound: fora.team_evidence.defects), so a later, partial run lowers nothing. While
    no run has such a pair, nobody judges: every answer is unmeasured."""
    from fora import combined, config, team_evidence  # imported late: the evolve workers import this module

    if problem.checker:
        return problem.checker
    root = Path(settings.runs_dir) / problem.slug
    kits = [*root.glob("*/a5_private/kit.json"), *root.glob("*/*/a5_private/kit.json")]
    names = list(dict.fromkeys(p.relative_to(root).parts[0] for p in
                               sorted(kits, key=lambda p: p.stat().st_mtime, reverse=True)))
    # A combined run can stop before writing its first kit. It still establishes the two-verifier rule.
    teams = {p.parent.name for folder in (combined.TEAM, *combined.VERIFIERS.values())
             for p in root.glob(f"*/{folder}") if p.is_dir()}
    need_pair = bool(teams) or (isinstance(settings, config.Settings) and combined.enabled(settings))

    def judge(name: str) -> Judge:
        if name in teams:
            return Judge(python, combined.kit_folders(root / name), PAIR)
        runs = {}
        for path in sorted(p for p in kits if p.relative_to(root).parts[0] == name):
            kit = _a5().load_kit(path.parent.parent)
            if kit is not None:  # the final step holds a copy of its winner's kit
                runs.setdefault(kit.verifier, path.parent.parent)
        return Judge(python, runs.values(), PAIR if need_pair else None)

    if not need_pair:
        return judge(names[0]) if names else Judge(python, [])
    for name in names:
        candidate = judge(name)
        voters = candidate.verifiers()
        if len(voters) < PAIR:
            continue
        if name in teams:
            # A combined verifier can borrow its partner's examples during the recorded self-test.
            if any(team_evidence.defects(root / name).values()) or not any(examples(v.kit) for v in voters):
                continue
        elif not all(examples(v.kit) and not examine(python, v) for v in voters):
            # Earlier paired tracks have no combined self-test record. Each must prove itself.
            continue
        return candidate
    return Judge(python, [], PAIR)


def witness_verifier(ctx: Context):
    """fora.instances' `verifier` for a generator's witness when no checker is published: the context's judge, so a
    reference is a recomputed value too; None until the required kits exist."""
    judge = _judge(ctx)
    if len(judge.verifiers()) < judge.required:
        return None

    def check(instance: str, solution: str) -> dict:
        answer = json.loads(Path(solution).read_text())
        claimed = answer.get("objective_value") if isinstance(answer, dict) else None
        found = judge(instance, Path(solution), claimed if _numeric(claimed) else None)
        if found["status"] == CHECKER_ERROR:
            raise RuntimeError(found["message"])
        return {"feasible": found["status"] == OK, "objective": found["objective"], "violations": [found["message"]]}
    return check


def job_entry(problem: Problem, ctx: Context) -> dict:
    """What an evolve-worker job adds for its evaluator when no checker is published: the kits' run folders (never a
    verifier's code, never in a prompt). {} with a published checker: the job is unchanged."""
    if problem.checker:
        return {}
    judge = _judge(ctx)
    return {"judge": {"runs": [str(r) for r in judge.runs], "required": judge.required}}


def of_job(job: dict) -> str | Judge | None:
    """The `checker` of an evolve-worker job."""
    entry = job.get("judge")
    return job.get("checker") or (Judge(job["python"], entry["runs"], entry["required"]) if entry else None)
