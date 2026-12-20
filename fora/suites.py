"""Evaluator-only suite store (amendment of 20 December 2026, sections 3 and 5, rollout P0·3: dataset hygiene).

Standard library only. Generic: nothing here names a problem.

Where. One store per problem, <state>/suites/<slug>/store.json (+ store.lock), shared by every run and track of
the problem, so that overlap is checked across tracks, earlier attempts and datasets. No author agent reads it,
nothing from it enters research memory or a prompt, and the case files of a suite stay under the run's
a5_private/ folder. state.json records suite ids and counts only.

Across worktrees (issue 09). The registry spans worktrees, so exposure must too: every store opened with
Store.of(settings, slug, problem) also writes and reads the EXPOSURE records of the problem SPECIFICATION beside the
shared registry, <registry>/<slug>/exposure/<spec id>/exposure.json (class Exposure): canonical and loose input
hashes, roles, generator versions and construction families, suites and their exposure history, per worktree, run
and track. Evaluator-only, like the store; it holds no input, no file path and, for sealed roles (stress,
validation, adversarial validation, final), no case name either: raw sealed inputs stay in each run's a5_private/.
Every overlap check (freeze, available, honest) consults it, so a case used for training in one worktree can never
enter scored validation in another, renamed, key-reordered or with permuted lists. A generator that made TRAINING
cases (its version, the sha256 prefix of its source) cannot make scored cases anywhere: a fresh seed alone does not
establish independence, so its cases are related training variants and stay development tests.
`python -m fora.suites share <state/suites> --worktree NAME` copies an existing worktree's store into it.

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
    frozen, unretired suite of that kind whose input was never registered under an unscored role (in this worktree
    or, through the shared exposure records, any other) and whose generator never made training cases.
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

from fora.types import ADV_VALIDATION, PUBLIC, REGRESSION, STRESS, TINY, TRAIN, VALIDATION, Case, digest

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
SEALED_ROLES = ("stress", VALIDATION, ADV_VALIDATION, FINAL)  # never named in shared records
TRAINING_ROLES = ("train",)  # a generator that made these makes related training variants, never scored cases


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


def generator_version(case: Case) -> str | None:
    """The version (fora.types.digest of the source) of the generator that wrote a case: expected
    ["generator_version"], else the generator.py that fora.instances leaves beside a generated dataset (the case's
    folder or its parent: train/, adversarial/kept/, adversarial/twins/). None when unknown."""
    given = (case.expected or {}).get("generator_version")
    if given:
        return str(given)
    folder = Path(case.path).parent
    for place in (folder, folder.parent):
        code = place / "generator.py"
        if code.is_file():
            try:
                return digest(code.read_text())
            except (OSError, UnicodeDecodeError):
                return None
    return None


def _add(row: dict, field: str, value) -> None:
    if value is not None and value not in row.setdefault(field, []):
        row[field].append(value)


# ------------------------------------------------------------------------------------- shared exposure


class Exposure:
    """Evaluator-only exposure records of ONE problem specification, shared by every worktree (issue 09):
    <registry>/<slug>/exposure/<spec id>/exposure.json (+ exposure.lock). Canonical and loose input hashes with their
    roles, worktrees, runs, tracks, suites and generator versions; generator versions with the roles and construction
    families they served; suites with their kind, generator, case hashes, status and exposure history. No input,
    no file path, and no case name of a sealed role (SEALED_ROLES)."""

    def __init__(self, folder: str | Path, problem: str, spec: str, worktree: str):
        self.folder = Path(folder)
        self.problem = problem
        self.spec = spec
        self.worktree = worktree
        self.path = self.folder / "exposure.json"

    @staticmethod
    def of(settings, slug: str, problem=None) -> "Exposure | None":
        """The shared records of the problem's current specification (fora.registry.spec_digest) beside the shared
        registry; None when the specification is unknown (no problem object and no problem data)."""
        try:
            from fora import registry

            if problem is None:
                problem = registry._problem(settings.data_dir, slug)
            if problem is None:
                return None
            spec = registry.spec_digest(problem)
            folder = registry.location(settings) / slug / "exposure" / spec[:16]
            return Exposure(folder, slug, spec, str(Path(settings.root).resolve()))
        except Exception:  # noqa: BLE001 - shared records are an extra check, never a reason to stop a run
            return None

    def _empty(self) -> dict:
        return {"version": 1, "problem": self.problem, "spec": self.spec, "cases": {}, "loose": {}, "generators": {},
                "suites": {}}

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return self._empty()
        for key, value in self._empty().items():
            data.setdefault(key, value)
        return data

    @contextlib.contextmanager
    def locked(self, write: bool):
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "exposure.lock", "a+") as handle:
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
        with self.locked(write=False) as data:
            return json.loads(json.dumps(data))


def _note_case(data: dict, digest: tuple[str, str], *, role_: str, name: str | None, run: str | None,
               track: str | None, suite: str | None = None, generator: str | None = None,
               worktree: str | None = None, shared: bool = False) -> None:
    """Record one sighting of an input (a store's or the shared records' data). Shared rows never name a sealed
    case."""
    exact, loose = digest
    row = data["cases"].setdefault(exact, {"loose": loose, "roles": [], "names": [], "runs": [], "tracks": [],
                                           "suites": [], "first": round(time.time(), 3)})
    _add(row, "roles", role_)
    if not (shared and role_ in SEALED_ROLES):
        _add(row, "names", name)
    _add(row, "runs", run)
    _add(row, "tracks", track)
    _add(row, "suites", suite)
    if generator:
        _add(row, "generators", generator)
    if shared:
        _add(row, "worktrees", worktree)
    data["loose"].setdefault(loose, exact)
    if generator:
        lineage = data.setdefault("generators", {}).setdefault(generator, {"roles": [], "runs": []})
        _add(lineage, "roles", role_)
        _add(lineage, "runs", run)
        if shared:
            _add(lineage, "worktrees", worktree)


def _lookup(data: dict | None, digest: tuple[str, str]) -> tuple[str | None, dict | None]:
    if not data:
        return None, None
    exact, loose = digest
    key = exact if exact in data["cases"] else data["loose"].get(loose)
    return key, (data["cases"].get(key) if key else None)


def _all_roles(data: dict, exact: str, loose: str) -> set[str]:
    """Every role an input has held, in this worktree's store and in the shared records (exact or loose match)."""
    roles: set[str] = set()
    for source in (data, data.get("_shared")):
        if not source:
            continue
        roles |= set((source["cases"].get(exact) or {}).get("roles", []))
        alias = source["loose"].get(loose)
        if alias and alias != exact:
            roles |= set((source["cases"].get(alias) or {}).get("roles", []))
    return roles


def _lineage(data: dict, version: str | None) -> str | None:
    """Why a generator version cannot make scored cases: it made TRAINING cases (here or in another worktree)."""
    if not version:
        return None
    for source, where in ((data, "this worktree"), (data.get("_shared"), "the shared records")):
        row = ((source or {}).get("generators") or {}).get(version) or {}
        used = sorted(set(row.get("roles") or []) & set(TRAINING_ROLES))
        if used:
            runs = ", ".join(r for r in (row.get("runs") or [])[:2] if r)
            trees = ", ".join(Path(w).name for w in (row.get("worktrees") or [])[:2] if w)
            return (f"related training variant: generator {version} also made {'/'.join(used)} cases ({where}"
                    + (f", worktree {trees}" if trees else "") + (f", run {runs}" if runs else "")
                    + "); a fresh seed alone does not establish independence")
    return None


# ----------------------------------------------------------------------------------------------- store


class Store:
    def __init__(self, folder: str | Path, problem: str = "", shared: Exposure | None = None):
        self.folder = Path(folder)
        self.problem = problem or self.folder.name
        self.path = self.folder / "store.json"
        self.shared = shared
        self.worktree = shared.worktree if shared else None
        self._thread = threading.Lock()

    @staticmethod
    def of(settings, slug: str, problem=None) -> "Store":
        """The problem's store in this worktree, linked to the shared exposure records of its specification
        (Exposure.of; `problem` gives the specification, else the problem data is read)."""
        return Store(Path(settings.state_dir) / "suites" / slug, slug, shared=Exposure.of(settings, slug, problem))

    # -------------------------------------------------------------- persistence

    def _empty(self) -> dict:
        return {"version": 1, "problem": self.problem, "cases": {}, "loose": {}, "suites": {}, "generators": {}}

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return self._empty()
        for key, value in self._empty().items():
            data.setdefault(key, value)
        return data

    @contextlib.contextmanager
    def _shared_locked(self, write: bool):
        if self.shared is None:
            yield None
            return
        with self.shared.locked(write) as data:
            yield data

    @contextlib.contextmanager
    def _locked(self, write: bool):
        """The store's data under its lock, with the shared records under theirs as data["_shared"] (None when the
        store has none). Locks are always taken in this order (store, then shared), so two stores never deadlock."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._thread, open(self.folder / "store.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                data = self._read()
                with self._shared_locked(write) as shared:
                    data["_shared"] = shared
                    yield data
                    data.pop("_shared", None)
                if write:
                    tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                    tmp.write_text(json.dumps(data, indent=1, default=str))
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def snapshot(self) -> dict:
        """The store's data; data["_shared"] holds the shared exposure records (or None)."""
        with self._locked(write=False) as data:
            return json.loads(json.dumps(data))

    # -------------------------------------------------------------- registration and overlap

    def _note(self, data: dict, digest: tuple[str, str], *, role_: str, name: str, run: str, track: str | None,
              suite: str | None = None, generator: str | None = None) -> None:
        _note_case(data, digest, role_=role_, name=name, run=run, track=track, suite=suite, generator=generator)
        if data.get("_shared") is not None:
            _note_case(data["_shared"], digest, role_=role_, name=name, run=run, track=track, suite=suite,
                       generator=generator, worktree=self.worktree, shared=True)

    def register(self, cases: list[Case], *, run: str, track: str | None = None, role_: str | None = None,
                 generator: str | None = None) -> int:
        """Record the inputs of an unscored dataset (public, tiny, train, regression, stress) for the overlap
        checks, here and in the shared exposure records, with the version of the generator that made each case
        (`generator`, else generator_version()). Idempotent. Returns how many cases were readable."""
        rows = [(c, hashes(c.path)) for c in cases]
        rows = [(c, h) for c, h in rows if h]
        if not rows:
            return 0
        versions = {c.name: generator or generator_version(c) for c, _ in rows}
        with self._locked(write=True) as data:
            for case, digest in rows:
                self._note(data, digest, role_=role_ or role(case), name=case.name, run=run, track=track,
                           generator=versions.get(case.name))
        return len(rows)

    @staticmethod
    def _row(data: dict, digest: tuple[str, str]) -> tuple[str | None, dict | None]:
        return _lookup(data, digest)

    @classmethod
    def _seen(cls, data: dict, digest: tuple[str, str]) -> str | None:
        key, row = cls._row(data, digest)
        if row:
            how = "the same input" if key == digest[0] else "a re-ordered copy of the input"
            return (f"{how} as {'/'.join(row['roles']) or 'a suite'} case {', '.join(row['names'][:3])} "
                    f"(run {', '.join(r for r in row['runs'][:2] if r)})")
        key, row = _lookup(data.get("_shared"), digest)
        if row:
            how = "the same input" if key == digest[0] else "a re-ordered copy of the input"
            names = ", ".join(row.get("names", [])[:3])
            trees = ", ".join(Path(w).name for w in row.get("worktrees", [])[:2] if w)
            return (f"{how} as {'/'.join(row['roles']) or 'a suite'} case{(' ' + names) if names else ''} in another "
                    f"worktree's records (worktree {trees or '?'}, run {', '.join(r for r in row['runs'][:2] if r)})")
        return None

    def overlaps(self, cases: list[Case]) -> dict[str, str]:
        """name -> why, for the cases whose input the store (or the shared records) already knows (any role, run,
        track, suite or worktree)."""
        found = {}
        data = self.snapshot()
        for case in cases:
            digest = hashes(case.path)
            why = "unreadable instance" if digest is None else self._seen(data, digest)
            if why:
                found[case.name] = why
        return found

    def _share_suite(self, data: dict, sid: str, **fields) -> None:
        shared = data.get("_shared")
        if shared is None:
            return
        record = shared["suites"].setdefault(sid, {"worktree": self.worktree, "exposures": []})
        exposures = fields.pop("exposure", None)
        record.update({k: v for k, v in fields.items() if v is not None})
        if exposures:
            record["exposures"] = (record.get("exposures") or [])[-(EXPOSURES_KEPT - 1):] + [exposures]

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
        version = (generator or {}).get("version")
        with self._locked(write=True) as data:
            related = _lineage(data, version) if kind in SCORED_KINDS else None
            kept, inside, names = [], set(), set()
            for case, digest, target in candidates:
                if related:  # the training distribution itself: a development test, never a scored one
                    dropped[case.name] = related
                    continue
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
                self._note(data, digest, role_=kind, name=case.name, run=run, track=track, suite=suite_id,
                           generator=version)
            data["suites"][suite_id] = record
            self._share_suite(data, suite_id, kind=kind, run=run, track=track, created=now, status=record["status"],
                              generator={k: (generator or {}).get(k) for k in ("role", "family", "version")},
                              cases=[d[0] for _, d, _ in kept])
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
        unbound, unexposed), as (record, cases). A suite whose input the store or the shared records have since
        seen under an unscored role (e.g. a training case registered after the freeze, here or in another worktree),
        or whose generator has since made training cases, is rejected before anyone runs it; None then means: draw a
        fresh suite."""
        with self._locked(write=True) as data:
            rows = sorted((s for s in data["suites"].values() if s["kind"] == kind and s["run"] == run
                           and s.get("track") == track and s["status"] == "frozen"), key=lambda s: -s["created"])
            for record in rows:
                if record.get("bound") or self.used(record):
                    continue
                clash = []
                related = _lineage(data, (record.get("generator") or {}).get("version")) if kind in SCORED_KINDS else None
                if related:
                    clash.append(related)
                for row in record["cases"]:
                    unscored = sorted(_all_roles(data, row["exact"], row["loose"]) & set(UNSCORED_ROLES))
                    if unscored:
                        clash.append(f"{row['name']}: also {'/'.join(unscored)}")
                if clash:
                    record["status"] = "rejected"
                    record["rejected"] = {"time": round(time.time(), 3),
                                          "why": "overlap found before any contender ran it: " + "; ".join(clash)[:600]}
                    self._share_suite(data, record["id"], status="rejected")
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
                self._share_suite(data, sid, kind=record.get("kind"), run=record.get("run"),
                                  exposure={k: entry.get(k) for k in ("time", "event", "run", "cases")}
                                  | {"worktree": self.worktree})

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
            self._share_suite(data, suite_id, bound=record["bound"])

    def retire(self, suite_id: str, *, by: str, why: str = "") -> bool:
        """Retire a suite after its one comparison (validation) or decision (final). Idempotent."""
        with self._locked(write=True) as data:
            record = data["suites"].get(suite_id)
            if record is None or record["status"] == "retired":
                return False
            record["status"] = "retired"
            record["retired"] = {"by": by, "time": round(time.time(), 3), "why": why[:300]}
            self._share_suite(data, suite_id, status="retired", retired={"by": by, "time": record["retired"]["time"]})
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
                    shared = (data.get("_shared") or {}).get("cases", {}).get(row["exact"])
                    if shared is not None:
                        _add(shared, "roles", "regression")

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
    name and input hash), carries a numeric witness_objective, its input was never registered under an unscored
    role (public, tiny, train, regression, stress) in this worktree or any other (the shared exposure records), and
    its generator never made training cases. Everything else of a scored kind is dropped, with the reason. Unscored kinds pass unchanged: nothing here can turn a training or regression case into a scored one."""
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
            unscored = sorted(_all_roles(data, digest[0], digest[1]) & set(UNSCORED_ROLES))
            related = _lineage(data, (record.get("generator") or {}).get("version"))
            if unscored:
                why = f"its input is also a {'/'.join(unscored)} case"
            elif related:
                why = related
        if why:
            dropped[case.name] = why
        else:
            kept.append(case)
    return kept, dropped


# ------------------------------------------------------------------------------------ sharing old stores


def share(settings, folder: str | Path, *, worktree: str, problems: dict, runs_dir: str | Path | None = None,
          log=print) -> dict:
    """Copy a worktree's existing stores (<state>/suites/<slug>/store.json) into the shared exposure records of each
    problem's CURRENT specification (issue 09), labelled with `worktree`: every input hash with its roles, runs,
    tracks and suites (names only for inputs that held unscored roles alone), every suite with its kind, generator,
    case hashes, status and exposure count, and the generator lineage. Old stores did not record which generator made
    a training case: with `runs_dir`, the generator.py files of each training run's datasets (cases/train,
    cases/adversarial) are hashed instead. Idempotent; the source is only read."""
    report: dict[str, dict | str] = {}
    for path in sorted(Path(folder).glob("*/store.json")):
        slug = path.parent.name
        problem = problems.get(slug)
        exposure = Exposure.of(settings, slug, problem) if problem is not None else None
        if exposure is None:
            report[slug] = "skipped: no problem data (no specification to key the records by)"
            log(f"{slug}: {report[slug]}")
            continue
        local = json.loads(path.read_text())
        counts = {"cases": 0, "suites": 0, "generators": 0}
        with exposure.locked(write=True) as shared:
            for exact, row in (local.get("cases") or {}).items():
                roles = list(row.get("roles") or [])
                target = shared["cases"].setdefault(exact, {"loose": row.get("loose"), "roles": [], "names": [],
                                                            "runs": [], "tracks": [], "suites": [],
                                                            "first": row.get("first")})
                for field in ("roles", "runs", "tracks", "suites"):
                    for value in row.get(field) or []:
                        _add(target, field, value)
                if roles and not set(roles) & set(SEALED_ROLES):
                    for value in row.get("names") or []:
                        _add(target, "names", value)
                _add(target, "worktrees", worktree)
                if row.get("loose"):
                    shared["loose"].setdefault(row["loose"], exact)
                counts["cases"] += 1
                if "train" in roles and runs_dir:
                    for run in row.get("runs") or []:
                        for sub in ("train", "adversarial"):
                            code = Path(runs_dir) / str(run) / "cases" / sub / "generator.py"
                            if code.is_file():
                                version = digest(code.read_text())
                                lineage = shared["generators"].setdefault(version, {"roles": [], "runs": []})
                                _add(lineage, "roles", "train")
                                _add(lineage, "runs", run)
                                _add(lineage, "worktrees", worktree)
                                _add(target, "generators", version)
            for version, row in (local.get("generators") or {}).items():
                lineage = shared["generators"].setdefault(version, {"roles": [], "runs": []})
                for field in ("roles", "runs"):
                    for value in row.get(field) or []:
                        _add(lineage, field, value)
                _add(lineage, "worktrees", worktree)
            for sid, record in (local.get("suites") or {}).items():
                gen = {k: (record.get("generator") or {}).get(k) for k in ("role", "family", "version")}
                shared["suites"][sid] = {"kind": record.get("kind"), "worktree": worktree, "run": record.get("run"),
                                         "track": record.get("track"), "created": record.get("created"),
                                         "status": record.get("status"), "generator": gen,
                                         "cases": [c.get("exact") for c in record.get("cases") or []],
                                         "exposures": [{k: e.get(k) for k in ("time", "event", "run", "cases")}
                                                       for e in (record.get("exposures") or [])][-EXPOSURES_KEPT:],
                                         "retired": {k: (record.get("retired") or {}).get(k) for k in ("by", "time")}
                                         if record.get("retired") else None}
                counts["suites"] += 1
                if gen.get("version"):
                    lineage = shared["generators"].setdefault(gen["version"], {"roles": [], "runs": []})
                    _add(lineage, "roles", record.get("kind"))
                    _add(lineage, "runs", record.get("run"))
                    _add(lineage, "worktrees", worktree)
            counts["generators"] = len(shared["generators"])
        report[slug] = {"exposure": str(exposure.path), **counts}
        log(f"{slug}: {counts['cases']} input(s), {counts['suites']} suite(s) shared -> {exposure.path}")
    return report


def main(argv=None) -> None:
    import argparse

    from fora import config, registry

    parser = argparse.ArgumentParser(prog="python -m fora.suites", description="Evaluator-only suite records.")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_share = sub.add_parser("share", help="copy a worktree's state/suites stores into the shared exposure records")
    p_share.add_argument("folder", help="a state/suites folder (read only)")
    p_share.add_argument("--worktree", required=True, help="a label for the source worktree")
    p_share.add_argument("--runs", help="the same worktree's runs/ folder (training generator lineage)")
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    if args.command == "share":
        folder = Path(args.folder).resolve()
        problems = {p.parent.name: registry._problem(data_dir, p.parent.name) for p in folder.glob("*/store.json")}
        print(json.dumps(share(settings, folder, worktree=args.worktree,
                               problems={s: p for s, p in problems.items() if p is not None},
                               runs_dir=Path(args.runs).resolve() if args.runs else None), indent=2))


if __name__ == "__main__":
    main()
