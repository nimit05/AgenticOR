"""Evaluator-only suite store (amendment of 20 December 2026, sections 3 and 5, rollout P0·3: dataset hygiene).

Standard library only. Generic: nothing here names a problem.

Where. One store per problem, <state>/suites/<slug>/store.json (+ store.lock), shared by every run and track of
the problem, so that overlap is checked across tracks, earlier attempts and datasets. No author agent reads it,
nothing from it enters research memory or a prompt, and the case files of a suite stay under the run's
a5_private/ folder. state.json records suite ids and counts only.

Dataset roles (amendment section 3; the comparison's weights are fora/selection.py's):

| Role (Case.kind)                     | Made by                                     | Use                                | Score |
|--------------------------------------|---------------------------------------------|------------------------------------|-------|
| public, tiny                         | portal, A5                                  | format, feasibility, known answers | 0%    |
| train (A6 probes, twins, holdout)    | A6                                          | A2-A4 diagnostics                  | 0%    |
| regression, stress (C2)              | disclosures, A6 defeats, A5                 | A5's checks of known defects       | 0%    |
| validation                           | A5's ordinary generator (independent)       | promotion score                    | 70%   |
| adversarial_validation               | A5's adversarial generator (independent)    | promotion score                    | 30%   |
| stress in a suite of kind "final"    | A5, fresh per C5                            | the single frozen winner only      | 0%    |

What the store records
  cases   canonical input hash -> every role the input has held (public, tiny, train, regression, stress,
          validation, adversarial_validation, final), its names, runs, tracks and suites
  suites  id -> kind, run, track, generator (role, version = sha256 of the source, construction family, what it
          is independent of), per case: name, hashes, seed, knobs, limit, reference (the witness objective),
          witness path, the published checker's measured time and memory on the witness, features exercised,
          measures; status (frozen -> retired | rejected), the decision that retired it, the candidate a final
          suite was opened for, the exposure history, disclosed failures and defective tests

Rules
  - Canonical hash: the instance JSON with keys sorted, integral floats written as integers, no whitespace. A
    renamed file or case, or re-ordered keys, hash the same. A second "loose" hash also sorts every list, so a
    copy with permuted entities is caught too.
  - A scored or final case needs expected["feasible"] true and a numeric expected["witness_objective"] (a
    checker-verified feasible solution); its witness path is recorded. freeze() writes expected["suite_id"].
  - freeze() drops cases without a verified witness, duplicates inside the suite and any input the store has
    seen before under any role, run or track; a suite left without a case raises EmptySuite (an empty final
    suite is rejected: C5 holds).
  - A validation suite retires after one comparison, a final suite after one decision. A retired, rejected,
    bound or already exposed suite is never handed out again (available()); draw a fresh one.
  - A final suite is bound to the one candidate it verifies (bind()): C5 never ranks runners-up on it.
  - honest() is the label check of every comparison's case list: a scored kind survives only as a member of a
    frozen, unretired suite of that kind whose input was never registered under an unscored role.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import threading
import time
from dataclasses import replace
from pathlib import Path

from fora.types import ADV_VALIDATION, PUBLIC, REGRESSION, STRESS, TINY, TRAIN, VALIDATION, Case

FINAL = "final"  # the suite kind of a C5 final set (its cases have Case.kind STRESS)
SUITE_KINDS = (VALIDATION, ADV_VALIDATION, FINAL)
SCORED_KINDS = (VALIDATION, ADV_VALIDATION)  # the only kinds that may carry ranking weight
ROLE_OF_KIND = {PUBLIC: "public", TINY: "tiny", TRAIN: "train", REGRESSION: "regression", STRESS: "stress",
                VALIDATION: VALIDATION, ADV_VALIDATION: ADV_VALIDATION}
UNSCORED_ROLES = ("public", "tiny", "train", "regression", "stress")
MINIMUM = {VALIDATION: 3, ADV_VALIDATION: 2, FINAL: 2}  # pilot settings (amendment section 3)
SHORT = {VALIDATION: "val", ADV_VALIDATION: "adv", FINAL: "fin"}
EXPOSURES_KEPT = 60  # exposure entries kept per suite
CASE_FIELDS = ("seed", "knobs", "levels", "measures", "features", "entities", "size_ratio", "checker_seconds",
               "checker_mb")


class EmptySuite(ValueError):
    """No case of a suite survived the checks (no verified witness, duplicates, earlier use)."""


class Bound(RuntimeError):
    """A final suite was opened for another candidate: C5 verifies the single frozen winner only."""


# ------------------------------------------------------------------------------------- canonical hashes


def _norm(value):
    if isinstance(value, float) and math.isfinite(value) and value == int(value) and abs(value) < 2 ** 53:
        return int(value)
    if isinstance(value, dict):
        return {str(k): _norm(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    return value


def canonical(value) -> str:
    """Key-order independent JSON text of a value (integral floats as integers)."""
    return json.dumps(_norm(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _loose(value):
    if isinstance(value, dict):
        return {k: _loose(v) for k, v in value.items()}
    if isinstance(value, list):
        return sorted((_loose(v) for v in value), key=canonical)
    return value


_HASHES: dict[tuple, tuple[str, str] | None] = {}
_HASH_LOCK = threading.Lock()


def hashes(path: str | Path) -> tuple[str, str] | None:
    """(exact, loose) sha256 of an instance file's canonical JSON, or None when it cannot be read. Independent of
    the file name and of key order; the loose hash is also independent of list order."""
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return None
    key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    with _HASH_LOCK:
        if key in _HASHES:
            return _HASHES[key]
    try:
        data = _norm(json.loads(path.read_text()))
        exact = hashlib.sha256(canonical(data).encode()).hexdigest()
        loose = hashlib.sha256(canonical(_loose(data)).encode()).hexdigest()
        found = (exact, loose)
    except (OSError, ValueError, RecursionError):
        found = None
    with _HASH_LOCK:
        _HASHES[key] = found
    return found


def witness_objective(case: Case) -> float | None:
    """The reference of a scored or final case: the objective of its checker-verified witness."""
    expected = case.expected or {}
    if expected.get("feasible") is not True:
        return None
    value = expected.get("witness_objective")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def role(case: Case) -> str:
    return ROLE_OF_KIND.get(case.kind, str(case.kind))


def suite_ids(cases: list[Case]) -> list[str]:
    return sorted({(c.expected or {}).get("suite_id") for c in cases if (c.expected or {}).get("suite_id")})


# ----------------------------------------------------------------------------------------------- store


class Store:
    def __init__(self, folder: str | Path, problem: str = ""):
        self.folder = Path(folder)
        self.problem = problem or self.folder.name
        self.path = self.folder / "store.json"
        self._thread = threading.Lock()

    @staticmethod
    def of(settings, slug: str) -> "Store":
        return Store(Path(settings.state_dir) / "suites" / slug, slug)

    # -------------------------------------------------------------- persistence

    def _empty(self) -> dict:
        return {"version": 1, "problem": self.problem, "cases": {}, "loose": {}, "suites": {}}

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return self._empty()
        for key, value in self._empty().items():
            data.setdefault(key, value)
        return data

    @contextlib.contextmanager
    def _locked(self, write: bool):
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._thread, open(self.folder / "store.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                data = self._read()
                yield data
                if write:
                    tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                    tmp.write_text(json.dumps(data, indent=1, default=str))
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def snapshot(self) -> dict:
        with self._locked(write=False) as data:
            return json.loads(json.dumps(data))

    # -------------------------------------------------------------- registration and overlap

    @staticmethod
    def _note(data: dict, digest: tuple[str, str], *, role_: str, name: str, run: str, track: str | None,
              suite: str | None = None) -> None:
        exact, loose = digest
        row = data["cases"].setdefault(exact, {"loose": loose, "roles": [], "names": [], "runs": [], "tracks": [],
                                               "suites": [], "first": round(time.time(), 3)})
        for key, value in (("roles", role_), ("names", name), ("runs", run), ("tracks", track), ("suites", suite)):
            if value is not None and value not in row[key]:
                row[key].append(value)
        data["loose"].setdefault(loose, exact)

    def register(self, cases: list[Case], *, run: str, track: str | None = None, role_: str | None = None) -> int:
        """Record the inputs of an unscored dataset (public, tiny, train, regression, stress) for the overlap
        checks. Idempotent. Returns how many cases were readable."""
        rows = [(c, hashes(c.path)) for c in cases]
        rows = [(c, h) for c, h in rows if h]
        if not rows:
            return 0
        with self._locked(write=True) as data:
            for case, digest in rows:
                self._note(data, digest, role_=role_ or role(case), name=case.name, run=run, track=track)
        return len(rows)

    @staticmethod
    def _row(data: dict, digest: tuple[str, str]) -> tuple[str | None, dict | None]:
        exact, loose = digest
        key = exact if exact in data["cases"] else data["loose"].get(loose)
        return key, (data["cases"].get(key) if key else None)

    @classmethod
    def _seen(cls, data: dict, digest: tuple[str, str]) -> str | None:
        key, row = cls._row(data, digest)
        if not row:
            return None
        how = "the same input" if key == digest[0] else "a re-ordered copy of the input"
        return (f"{how} as {'/'.join(row['roles']) or 'a suite'} case {', '.join(row['names'][:3])} "
                f"(run {', '.join(r for r in row['runs'][:2] if r)})")

    def overlaps(self, cases: list[Case]) -> dict[str, str]:
        """name -> why, for the cases whose input the store already knows (any role, run, track or suite)."""
        found = {}
        data = self.snapshot()
        for case in cases:
            digest = hashes(case.path)
            why = "unreadable instance" if digest is None else self._seen(data, digest)
            if why:
                found[case.name] = why
        return found

    # -------------------------------------------------------------- suites

    def freeze(self, kind: str, cases: list[Case], *, run: str, track: str | None = None,
               generator: dict | None = None, info: dict[str, dict] | None = None, minimum: int | None = None,
               purpose: str = "") -> dict:
        """Check and freeze a suite before any contender runs it. Returns {"suite": record, "cases": [Case with
        expected["suite_id"]], "dropped": {name: why}}. Raises EmptySuite when no case survives (the rejected
        suite stays on record)."""
        if kind not in SUITE_KINDS:
            raise ValueError(f"unknown suite kind {kind!r}; use one of {SUITE_KINDS}")
        info = info or {}
        dropped: dict[str, str] = {}
        candidates = []
        for case in cases:
            target = witness_objective(case)
            if target is None:
                dropped[case.name] = "no checker-verified witness (a scored or final case needs one)"
                continue
            if kind in SCORED_KINDS and case.kind != kind:
                dropped[case.name] = f"kind {case.kind} in a {kind} suite"
                continue
            if kind == FINAL and case.kind != STRESS:
                dropped[case.name] = f"kind {case.kind} in a final suite (final cases are sealed STRESS cases)"
                continue
            digest = hashes(case.path)
            if digest is None:
                dropped[case.name] = "unreadable instance"
                continue
            candidates.append((case, digest, target))
        minimum = MINIMUM[kind] if minimum is None else int(minimum)
        with self._locked(write=True) as data:
            kept, inside, names = [], set(), set()
            for case, digest, target in candidates:
                if digest[0] in inside or digest[1] in inside or case.name in names:
                    dropped[case.name] = "duplicate of another case of this suite"
                    continue
                why = self._seen(data, digest)
                if why:
                    dropped[case.name] = f"seen before: {why}"
                    continue
                inside |= set(digest)
                names.add(case.name)
                kept.append((case, digest, target))
            now = round(time.time(), 3)
            body = "|".join([kind, run, str(track), str(now), *(d[0] for _, d, _ in kept)])
            suite_id = f"{SHORT[kind]}-{hashlib.sha256(body.encode()).hexdigest()[:12]}"
            record = {"id": suite_id, "kind": kind, "problem": self.problem, "run": run, "track": track,
                      "purpose": purpose, "created": now, "frozen": now if kept else None,
                      "status": "frozen" if kept else "rejected", "minimum": minimum,
                      "sufficient": len(kept) >= minimum, "generator": dict(generator or {}), "dropped": dropped,
                      "cases": [], "exposures": [], "retired": None, "bound": None, "disclosed": [], "defects": {}}
            out = []
            for case, digest, target in kept:
                extra = dict(info.get(case.name) or {})
                expected = dict(case.expected or {}) | {"suite_id": suite_id, "witness_objective": target}
                for key in ("checker_seconds", "checker_mb"):
                    if key not in extra and isinstance(expected.get(key), (int, float)):
                        extra[key] = expected[key]
                out.append(replace(case, expected=expected))
                record["cases"].append({
                    "name": case.name, "path": case.path, "kind": case.kind, "limit": case.time_limit,
                    "exact": digest[0], "loose": digest[1], "witness": expected.get("witness"),
                    "witness_objective": target, "expected": expected,
                    **{k: extra[k] for k in CASE_FIELDS if k in extra}})
                self._note(data, digest, role_=kind, name=case.name, run=run, track=track, suite=suite_id)
            data["suites"][suite_id] = record
        if not out:
            raise EmptySuite(f"{kind} suite {suite_id} rejected: no case survived"
                             + (": " + "; ".join(f"{n}: {w}" for n, w in list(dropped.items())[:6]) if dropped
                                else " (no case was drawn)"))
        return {"suite": record, "cases": out, "dropped": dropped}

    def suite(self, suite_id: str) -> dict | None:
        return self.snapshot()["suites"].get(suite_id)

    def suites(self, *, run: str | None = None, kind: str | None = None) -> list[dict]:
        rows = self.snapshot()["suites"].values()
        return sorted((s for s in rows if (run is None or s["run"] == run) and (kind is None or s["kind"] == kind)),
                      key=lambda s: s["created"])

    @staticmethod
    def used(record: dict) -> bool:
        """Some contender has already run (some of) the suite's cases."""
        return bool(record.get("exposures"))

    def available(self, kind: str, *, run: str, track: str | None = None) -> tuple[dict, list[Case]] | None:
        """The latest frozen suite of `kind` for this run and track that no contender has run yet (unretired,
        unbound, unexposed), as (record, cases). A suite whose input the store has since seen under an unscored
        role (e.g. a training case registered after the freeze) is rejected before anyone runs it; None then
        means: draw a fresh suite."""
        with self._locked(write=True) as data:
            rows = sorted((s for s in data["suites"].values() if s["kind"] == kind and s["run"] == run
                           and s.get("track") == track and s["status"] == "frozen"), key=lambda s: -s["created"])
            for record in rows:
                if record.get("bound") or self.used(record):
                    continue
                clash = []
                for row in record["cases"]:
                    roles = set((data["cases"].get(row["exact"]) or {}).get("roles", []))
                    alias = data["loose"].get(row["loose"])
                    if alias and alias != row["exact"]:
                        roles |= set((data["cases"].get(alias) or {}).get("roles", []))
                    unscored = sorted(roles & set(UNSCORED_ROLES))
                    if unscored:
                        clash.append(f"{row['name']}: also {'/'.join(unscored)}")
                if clash:
                    record["status"] = "rejected"
                    record["rejected"] = {"time": round(time.time(), 3),
                                          "why": "overlap found before any contender ran it: " + "; ".join(clash)[:600]}
                    continue
                return json.loads(json.dumps(record)), [self.case_of(row) for row in record["cases"]]
        return None

    @staticmethod
    def case_of(row: dict) -> Case:
        return Case(name=row["name"], path=row["path"], time_limit=int(row["limit"]), kind=row["kind"],
                    expected=dict(row.get("expected") or {}))

    def expose(self, suite_ids_, *, event: str, run: str, candidate: str | None = None,
               cases: int | None = None) -> None:
        """Exposure history: a contender ran (some of) the suite's cases."""
        ids = sorted({s for s in suite_ids_ if s})
        if not ids:
            return
        with self._locked(write=True) as data:
            for sid in ids:
                record = data["suites"].get(sid)
                if record is None:
                    continue
                entry = {"time": round(time.time(), 3), "event": event, "run": run}
                if candidate:
                    entry["candidate"] = candidate
                if cases is not None:
                    entry["cases"] = cases
                record["exposures"] = (record.get("exposures") or [])[-(EXPOSURES_KEPT - 1):] + [entry]

    def bind(self, suite_id: str, candidate: str) -> None:
        """Open a final suite for exactly one candidate (its sha256). Raises Bound for any other."""
        with self._locked(write=True) as data:
            record = data["suites"].get(suite_id)
            if record is None:
                raise KeyError(suite_id)
            if record["kind"] != FINAL:
                raise ValueError(f"{suite_id} is a {record['kind']} suite; only final suites are bound")
            bound = record.get("bound")
            if bound and bound.get("candidate") != candidate:
                raise Bound(f"final suite {suite_id} verifies {bound['candidate'][:12]} only; C5 never ranks "
                            "another candidate on an opened final suite")
            if record["status"] != "frozen":
                raise Bound(f"final suite {suite_id} is {record['status']}: it decides nothing more")
            record["bound"] = {"candidate": candidate, "time": round(time.time(), 3)}

    def retire(self, suite_id: str, *, by: str, why: str = "") -> bool:
        """Retire a suite after its one comparison (validation) or decision (final). Idempotent."""
        with self._locked(write=True) as data:
            record = data["suites"].get(suite_id)
            if record is None or record["status"] == "retired":
                return False
            record["status"] = "retired"
            record["retired"] = {"by": by, "time": round(time.time(), 3), "why": why[:300]}
            return True

    def sync_decisions(self, decisions: list[dict] | None) -> list[str]:
        """Retire every suite a recorded comparison decision lists (state.json "decisions": {"id", "suite_ids",
        ...}). Returns the newly retired ids."""
        retired = []
        for decision in decisions or []:
            if not isinstance(decision, dict):
                continue
            for sid in decision.get("suite_ids") or []:
                if self.retire(str(sid), by=str(decision.get("id") or "decision"), why=str(decision.get("why") or "")):
                    retired.append(str(sid))
        return retired

    def disclose(self, suite_id: str, names: list[str]) -> None:
        """Failures of a closed suite moved into regression: their inputs now also hold the regression role."""
        if not names:
            return
        with self._locked(write=True) as data:
            record = data["suites"].get(suite_id)
            if record is None:
                return
            for row in record["cases"]:
                if row["name"] in names and row["name"] not in record["disclosed"]:
                    record["disclosed"].append(row["name"])
                    known = data["cases"].get(row["exact"])
                    if known is not None and "regression" not in known["roles"]:
                        known["roles"].append("regression")

    def defect(self, suite_id: str, name: str, why: str) -> None:
        """A defective test: the published checker could not judge a contender's answer on this case (a missing
        measurement, never a solver failure). The case is not drawn again (its input stays known)."""
        with self._locked(write=True) as data:
            record = data["suites"].get(suite_id)
            if record is not None:
                record.setdefault("defects", {})[name] = why[:300]

    def annotate(self, suite_id: str, **fields) -> None:
        with self._locked(write=True) as data:
            if suite_id in data["suites"]:
                data["suites"][suite_id].update(fields)

    def sealed_names(self, run: str) -> set[str]:
        """Names of this run's suite cases that were never disclosed (they stay out of shared records)."""
        out = set()
        for record in self.snapshot()["suites"].values():
            if record["run"] == run:
                out |= {row["name"] for row in record["cases"] if row["name"] not in record.get("disclosed", [])}
        return out

    def summary(self, run: str | None = None) -> list[dict]:
        """Counts only (no case names): for state.json and reports."""
        out = []
        for s in self.suites(run=run):
            out.append({"id": s["id"], "kind": s["kind"], "status": s["status"], "cases": len(s["cases"]),
                        "minimum": s["minimum"], "sufficient": s["sufficient"], "dropped": len(s["dropped"]),
                        "generator": {k: s["generator"].get(k) for k in ("role", "family", "version")},
                        "exposures": len(s.get("exposures") or []), "retired_by": (s.get("retired") or {}).get("by"),
                        "bound": bool(s.get("bound")), "defects": len(s.get("defects") or {}),
                        "gaps": s.get("gaps") or [], "features": s.get("features")})
        return out


# ------------------------------------------------------------------------------------------- label check


def honest(cases: list[Case], store: Store | None) -> tuple[list[Case], dict[str, str]]:
    """The label check of a comparison's case list. A case of a scored kind (VALIDATION, ADV_VALIDATION) stays only
    when it is a member of a frozen, unretired suite of exactly that kind (its expected["suite_id"], matched by
    name and input hash), carries a numeric witness_objective, and its input was never registered under an
    unscored role (public, tiny, train, regression, stress). Everything else of a scored kind is dropped, with the
    reason. Unscored kinds pass unchanged: nothing here can turn a training or regression case into a scored one."""
    kept, dropped = [], {}
    data = store.snapshot() if store is not None else None
    for case in cases:
        if case.kind not in SCORED_KINDS:
            kept.append(case)
            continue
        sid = (case.expected or {}).get("suite_id")
        record = (data or {}).get("suites", {}).get(sid) if sid else None
        digest = hashes(case.path)
        why = None
        if data is None:
            why = "no suite store to check the label against"
        elif witness_objective(case) is None:
            why = "no checker-verified witness objective"
        elif record is None:
            why = "not a member of a frozen suite"
        elif record["kind"] != case.kind:
            why = f"its suite {sid} is a {record['kind']} suite"
        elif record["status"] != "frozen":
            why = f"its suite {sid} is {record['status']}"
        elif digest is None or not any(r["name"] == case.name and r["exact"] == digest[0] for r in record["cases"]):
            why = f"its input or name differs from the one frozen in {sid}"
        else:
            roles = set((data["cases"].get(digest[0]) or {}).get("roles", []))
            alias = data["loose"].get(digest[1])
            if alias:
                roles |= set((data["cases"].get(alias) or {}).get("roles", []))
            unscored = sorted(roles & set(UNSCORED_ROLES))
            if unscored:
                why = f"its input is also a {'/'.join(unscored)} case"
        if why:
            dropped[case.name] = why
        else:
            kept.append(case)
    return kept, dropped
