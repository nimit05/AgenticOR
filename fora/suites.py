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
enter scored validation in another, renamed, key-reordered or with permuted lists. Records that cannot be read or
trusted (corrupt, unreadable, unlocatable; and, through their SEAL, missing, emptied, rolled back or edited: see
Exposure) are exposure UNKNOWN, never empty (Unreadable): never overwritten (a copy is kept beside them), never
written until repaired, or reset (Exposure.reset) and rebuilt (import_history(rebuild=...), Store.reconcile), and no
scored or final case is certified unseen meanwhile; unscored writes go to the local store only and are reconciled
later. A generator that made TRAINING cases (its version, the sha256 prefix of its source) cannot make scored or final
cases anywhere: a fresh seed alone does not establish independence, so its cases are related training variants and
stay development tests.
`python -m fora.suites share <state/suites> --worktree NAME` copies an existing worktree's store into it;
`python -m fora.suites reset-exposure SLUG --why TEXT` resets UNKNOWN records (keeping what they still hold).

Training history (issue 09, register of 21 December 2026). A generator row also carries a normalized FINGERPRINT
(generator_fingerprint: docstrings, comments, whitespace and consistent renames do not change it), so a cosmetic
change of a training generator is still a related training variant. Store.reconcile() pushes the store's rows that
never reached the shared records (written while they were unavailable); honest() and available() call it before
anything is scored. `python -m fora.suites import-history ROOT [ROOT ...] [--dry-run] [--report FILE]` imports the
TRAINING rows of archived evolution and research jobs (restarts included) and run records (state.json) of worktree
folders, read only: hashes, run, worktree, generator version, fingerprint and family, the original specification and
the lineage (unresolved: the run's own training generators are recorded instead), and an idempotent history entry per
(worktree, source file, case name). Sealed rows are counted only; duplicates share one record; re-import adds nothing.
With --rebuild WHY, UNKNOWN records (missing, emptied, rolled back, lost seal) are reset first and rebuilt from them.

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
  - freeze() drops cases without a verified witness, duplicates inside the suite, any input the store has seen
    before under any role, run or track, and every case whose generator made training cases (version or
    fingerprint; each case against its own generator, `made_by`), and certifies nothing while exposure is UNKNOWN;
    the same for every suite kind, final included (review P1, 22 December). A suite left without a case raises
    EmptySuite (an empty final suite is rejected: C5 holds).
  - A validation suite retires after one comparison, a final suite after one decision. A retired, rejected,
    bound or already exposed suite is never handed out again (available()); draw a fresh one.
  - A final suite is bound to the one candidate it verifies (bind()): C5 never ranks runners-up on it.
  - honest() is the label check of every comparison's case list: a scored kind survives only as a member of a
    frozen, unretired suite of that kind whose input was never registered under an unscored role (in this worktree
    or, through the shared exposure records, any other) and whose generator never made training cases.
"""

from __future__ import annotations

import ast
import contextlib
import fcntl
import functools
import hashlib
import json
import math
import os
import shutil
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
SEAL_FILE = "exposure.seal.json"  # the exposure records' seal beside them (Exposure; a mirror sits outside exposure/)
RECOVERY = ("restore the file, or reset the records explicitly (`python -m fora.suites reset-exposure {slug} --why TEXT`; "
            "the reset keeps whatever the file found still holds) and rebuild what was lost from run artefacts "
            "(`python -m fora.suites import-history ROOT... --rebuild TEXT`; every worktree's store is pushed back by "
            "Store.reconcile before its next comparison)")


class EmptySuite(ValueError):
    """No case of a suite survived the checks (no verified witness, duplicates, earlier use)."""


class Bound(RuntimeError):
    """A final suite was opened for another candidate: C5 verifies the single frozen winner only."""


class Unreadable(RuntimeError):
    """The shared exposure records exist (or are configured, or their seal shows they existed) but cannot be read or
    trusted: missing, emptied, rolled back, edited, corrupt, or with a lost or corrupt seal. Exposure is UNKNOWN, never
    empty. They are never overwritten (a copy is quarantined beside them) and writes are refused until they are
    repaired or explicitly reset (Exposure.reset) and rebuilt (import_history, Store.reconcile)."""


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


@functools.lru_cache(maxsize=256)
def generator_fingerprint(source: str) -> str | None:
    """The normalized fingerprint of a generator's source (issue 09): sha256 of its syntax tree with docstrings (and
    other bare string statements) dropped and every identifier the module itself defines (assigned names, function and
    class names, arguments, import aliases, attributes it assigns such as self.x) replaced by a placeholder numbered in
    order of first appearance, per function for its arguments and local names; a keyword naming such an identifier is
    anonymous. Names it does not define (builtins, imported modules and their attributes) are kept. Whitespace,
    comments, docstrings and consistent renames give the same fingerprint; a changed constant or construction gives
    another. The tree is serialized here (empty fields omitted), not with ast.dump, whose output differs between
    Python versions. None when the source does not parse."""
    try:
        tree = ast.parse(source)
    except Exception:  # noqa: BLE001 - SyntaxError, ValueError (null bytes), RecursionError: no fingerprint
        return None
    nodes = list(ast.walk(tree))
    for node in nodes:  # docstrings and bare strings document; they construct nothing
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if isinstance(block, list) and block:
                kept = [s for s in block if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)
                                                 and isinstance(s.value.value, str))]
                if len(kept) != len(block):
                    setattr(node, field, kept or ([ast.Pass()] if field == "body" else []))
    defined: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            defined.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.alias) and node.asname:
            defined.add(node.asname)
        elif isinstance(node, ast.Attribute) and not isinstance(node.ctx, ast.Load):
            defined.add(node.attr)
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            defined.add(node.rest)
    scopes: dict = {}  # function or lambda -> its local names (arguments, names bound in its body)
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            local = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
            declared: set[str] = set()
            todo = list(node.body) if isinstance(node.body, list) else [node.body]
            while todo:
                sub = todo.pop()
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    local.add(sub.name)  # a nested definition: its own scope
                    continue
                if isinstance(sub, ast.Lambda):
                    continue
                if isinstance(sub, ast.Name) and not isinstance(sub.ctx, ast.Load):
                    local.add(sub.id)
                elif isinstance(sub, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and sub.name:
                    local.add(sub.name)
                elif isinstance(sub, ast.alias) and sub.asname:
                    local.add(sub.asname)
                elif isinstance(sub, (ast.Global, ast.Nonlocal)):
                    declared.update(sub.names)
                todo.extend(ast.iter_child_nodes(sub))
            scopes[node] = local - declared
    order: dict[str, str] = {}

    def placeholder(name: str, chain: tuple = ()) -> str:
        if name not in defined:
            return name
        for depth in range(len(chain) - 1, -1, -1):
            local, mapping = chain[depth]
            if name in local:
                return mapping.setdefault(name, f"#{depth}.{len(mapping)}")
        return order.setdefault(name, f"#{len(order)}")

    stack: list = [(tree, ())]
    while stack:  # pre-order, fields in order: the same placeholders for the same structure
        node, chain = stack.pop()
        inner = chain + ((scopes[node], {}),) if node in scopes else chain
        if isinstance(node, ast.Name):
            node.id = placeholder(node.id, chain)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node.name = placeholder(node.name, chain)
        elif isinstance(node, ast.arg):
            node.arg = placeholder(node.arg, chain)
        elif isinstance(node, ast.alias) and node.asname:
            node.asname = placeholder(node.asname, chain)
        elif isinstance(node, ast.Attribute):
            node.attr = placeholder(node.attr)
        elif isinstance(node, ast.keyword) and node.arg in defined:
            node.arg = "#keyword"
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name:
            node.name = placeholder(node.name, chain)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            node.rest = placeholder(node.rest, chain)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            node.names = [placeholder(n, chain) for n in node.names]
        stack.extend((child, inner) for child in reversed(list(ast.iter_child_nodes(node))))
    sha = hashlib.sha256()
    stack = [tree]
    while stack:  # iterative: a deeply nested expression cannot exhaust the recursion limit
        item = stack.pop()
        if isinstance(item, str):
            sha.update(item.encode())
        elif isinstance(item, ast.AST):
            parts: list = [f"({type(item).__name__}"]
            for field in item._fields:
                value = getattr(item, field, None)
                if (value is None or (isinstance(value, list) and not value) or field == "type_comment"
                        or (field == "kind" and isinstance(item, ast.Constant))):
                    continue
                parts += [f" {field}=", value if isinstance(value, (ast.AST, list)) else (value,)]
            stack.extend(reversed([*parts, ")"]))
        elif isinstance(item, list):
            stack.extend(reversed(["[", *(x for v in item for x in (v if isinstance(v, ast.AST) else (v,), ",")),
                                   "]"]))
        else:  # a leaf (identifier or constant): its type too, so 1, 1.0 and True differ
            sha.update(f"<{type(item[0]).__name__}:{item[0]!r}>".encode())
    return sha.hexdigest()


def _generator_file(case: Case) -> Path | None:
    """The generator.py beside a generated dataset (the case's folder or its parent), found as generator_version
    finds it."""
    folder = Path(case.path).parent
    for place in (folder, folder.parent):
        if (place / "generator.py").is_file():
            return place / "generator.py"
    return None


def _source_fingerprint(path, version: str | None) -> str | None:
    """generator_fingerprint of a generator file; None when it is unreadable or no longer holds `version`."""
    if not path:
        return None
    try:
        text = Path(path).read_text()
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    if version and digest(text) != version:
        return None
    return generator_fingerprint(text)


def _add(row: dict, field: str, value) -> None:
    if value is not None and value not in row.setdefault(field, []):
        row[field].append(value)


# ------------------------------------------------------------------------------------- shared exposure


class Exposure:
    """Evaluator-only exposure records of ONE problem specification, shared by every worktree (issue 09):
    <registry>/<slug>/exposure/<spec id>/exposure.json (+ exposure.lock). Canonical and loose input hashes with their
    roles, worktrees, runs, tracks, suites and generator versions; generator versions with the roles and construction
    families they served; suites with their kind, generator, case hashes, status and exposure history. No input,
    no file path, and no case name of a sealed role (SEALED_ROLES).

    The records are SEALED (review P1, 22 December): a missing, emptied, rolled-back or edited exposure.json must never
    read as "nothing was ever exposed". Every write (under exposure.lock) moves the records' "serial" on and updates
    the SEAL, kept in two copies: exposure.seal.json beside the records and, outside the specification folder,
    <registry>/<slug>/exposure-<spec id>.seal.json (the mirror; only for records in the registry layout), so that
    deleting or restoring exposure/<spec id>/ or exposure/ as a whole is still seen. A seal holds the serial, the
    sha256 of the exact bytes written, a hash chain over every sealed version, the entry counts, and while a write is
    under way the "pending" serial and sha256 (written before the records are replaced, settled after): an interrupted
    write leaves records the seal still vouches for. Reading (_load) raises Unreadable (exposure UNKNOWN) when
      - the records are missing but a seal (or a quarantined copy) shows they existed;
      - they are behind their seal (an older copy: rolled back, emptied, replaced by a backup) or differ from it
        (changed outside fora.suites: by hand, or by a worktree whose code does not keep the seal); a copy is held
        beside them (exposure.json.held-<sha256 prefix>) and the file stays as it was found;
      - they carry a serial but both seal copies are gone, a seal copy is corrupt, or two copies disagree.
    A brand-new specification (no records, no seal, no quarantined copy) starts empty and is sealed by its first
    write. Records written before the seal existed (no serial, no seal) are sealed where they are, unchanged but for
    the serial they gain, by the first use under the lock (a read takes the exclusive lock once for it; how:
    "migration"). The way back from UNKNOWN is an explicit operator decision: reset() (which keeps whatever the held
    file still knows) and a rebuild from run artefacts (import_history(rebuild=...), Store.reconcile of each
    worktree)."""

    def __init__(self, folder: str | Path, problem: str, spec: str, worktree: str, error: str | None = None):
        self.folder = Path(folder)
        self.problem = problem
        self.spec = spec
        self.worktree = worktree
        self.path = self.folder / "exposure.json"
        self.error = error  # why the records could not even be located (Exposure.of): exposure is UNKNOWN
        self.seal_path = self.folder / SEAL_FILE
        # the mirror lives outside exposure/: only for records in the registry layout <registry>/<slug>/exposure/<id>
        self.mirror_path = (self.folder.parent.parent / f"exposure-{self.folder.name}.seal.json"
                            if self.folder.name and self.folder.parent.name == "exposure" else None)

    @staticmethod
    def of(settings, slug: str, problem=None) -> "Exposure | None":
        """The shared records of the problem's current specification (fora.registry.spec_digest) beside the shared
        registry; None when the specification is unknown (no problem object and no problem data): no shared records
        are configured. Records that cannot be located (an error keying them) are not absent: the Exposure returned
        carries the error, and every read raises Unreadable (exposure UNKNOWN)."""
        try:
            from fora import registry

            if problem is None:
                problem = registry._problem(settings.data_dir, slug)
            if problem is None:
                return None
            spec = registry.spec_digest(problem)
            folder = registry.location(settings) / slug / "exposure" / spec[:16]
            return Exposure(folder, slug, spec, str(Path(settings.root).resolve()))
        except Exception as error:  # noqa: BLE001 - never a reason to stop a run, but never "no records" either
            return Exposure("", slug, "", str(getattr(settings, "root", "")), error=(
                f"the shared exposure records of {slug} could not be located ({type(error).__name__}: "
                f"{str(error)[:200]})"))

    def _empty(self) -> dict:
        return {"version": 1, "problem": self.problem, "spec": self.spec, "cases": {}, "loose": {}, "generators": {},
                "suites": {}}

    def _quarantine(self, raw: bytes, label: str = "corrupt") -> Path | None:
        """A copy of records that cannot be trusted beside them, exposure.json.<label>-<sha256 prefix> (once per
        content): "corrupt" when they do not parse, "held" when they parse but do not match their seal."""
        target = self.folder / f"exposure.json.{label}-{hashlib.sha256(raw).hexdigest()[:12]}"
        try:
            if not target.is_file():
                tmp = target.with_name(f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, target)
            return target
        except OSError:
            return None

    def _traces(self) -> list[str]:
        """Quarantined copies beside missing records: the records existed once."""
        try:
            return sorted(p.name for p in self.folder.glob("exposure.json.*-*") if not p.name.endswith(".tmp"))
        except OSError:
            return []

    # -------------------------------------------------------------- the seal

    def _seal_paths(self) -> list[Path]:
        return [self.seal_path] + ([self.mirror_path] if self.mirror_path else [])

    def _seal_copies(self) -> list[tuple[Path, dict | None, str | None]]:
        """(path, seal or None, why it is unusable or None) of every seal copy that exists."""
        out = []
        for path in self._seal_paths():
            try:
                raw = path.read_bytes()
            except FileNotFoundError:
                continue
            except OSError as error:
                out.append((path, None, f"unreadable ({type(error).__name__}: {error})"))
                continue
            try:
                seal = json.loads(raw)
                pending = seal.get("pending") if isinstance(seal, dict) else None
                if not (isinstance(seal, dict) and isinstance(seal.get("serial"), int) and seal["serial"] >= 0
                        and (seal.get("sha256") is None or isinstance(seal.get("sha256"), str))
                        and (pending is None or (isinstance(pending, dict) and isinstance(pending.get("serial"), int)
                                                 and isinstance(pending.get("sha256"), str)))):
                    raise ValueError("not an exposure seal")
                out.append((path, seal, None))
            except ValueError as error:
                out.append((path, None, f"corrupt ({type(error).__name__}: {str(error)[:120]})"))
        return out

    def _seal(self) -> dict | None:
        """The seal the records must match: None when no copy exists; else the copy with the highest serial, with
        "accepted" = the sha256 values the records may have (the sealed one and a pending write's; None stands for
        "no records yet"). Raises Unreadable when a copy is unusable or copies at the same serial disagree."""
        copies = self._seal_copies()
        bad = [f"{path} is {why}" for path, seal, why in copies if seal is None]
        if bad:
            raise Unreadable(f"the exposure seal {bad[0]}: whether the shared exposure records are complete cannot be "
                             f"established; {RECOVERY.format(slug=self.problem)}")
        if not copies:
            return None
        top = max(seal["serial"] for _, seal, _ in copies)
        tops = [seal for _, seal, _ in copies if seal["serial"] == top]
        if len({seal.get("sha256") for seal in tops}) > 1:
            raise Unreadable(f"the copies of the exposure seal of {self.path} disagree at serial {top}: whether the "
                             f"records are complete cannot be established; {RECOVERY.format(slug=self.problem)}")
        accepted = {tops[0].get("sha256")} | {s["pending"]["sha256"] for s in tops if s.get("pending")}
        chains = {s["pending"]["sha256"]: s["pending"].get("chain") for s in tops if s.get("pending")}
        return dict(tops[0]) | {"accepted": accepted, "chains": chains | {tops[0].get("sha256"): tops[0].get("chain")},
                                "copies": len(copies)}

    def _store_seal(self, seal: dict) -> None:
        """Write every seal copy (atomic per copy; under exposure.lock)."""
        text = json.dumps(seal, indent=1, default=str)
        for path in self._seal_paths():
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
            tmp.write_text(text)
            os.replace(tmp, path)

    def _replace_records(self, raw: bytes) -> None:
        tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, self.path)

    @staticmethod
    def _counts(data: dict) -> dict:
        return {k: len(data.get(k) or {}) for k in ("cases", "loose", "generators", "suites", "history")}

    def _commit(self, data: dict, current: dict, *, how: str, floor: int = 0) -> None:
        """Write the records and move their seal on (under the exclusive exposure.lock). Three steps, each atomic:
        the seal keeps vouching for `current` (the trusted version on disk: {"serial", "sha256" (None: no records),
        "chain", "counts"}) and names the new version as pending; the records are replaced; the seal settles on them.
        Whatever step an interruption stops, the records on disk are ones the seal vouches for. The new serial is one
        more than `current`'s and `floor` (the highest serial seen), so it never goes back."""
        serial = max(int(current.get("serial") or 0), int(floor or 0)) + 1
        data["serial"] = serial
        raw = json.dumps(data, indent=1, default=str).encode()
        sha = hashlib.sha256(raw).hexdigest()
        chain = hashlib.sha256(f"{current.get('chain') or ''}:{serial}:{sha}".encode()).hexdigest()
        base = {"version": 1, "problem": self.problem, "spec": self.spec}
        kept = {k: current.get(k) for k in ("serial", "sha256", "chain", "counts")} | {
            "serial": int(current.get("serial") or 0)}
        self._store_seal(base | kept | {"pending": {"serial": serial, "sha256": sha, "chain": chain},
                                        "time": round(time.time(), 3), "worktree": self.worktree, "how": how})
        self._replace_records(raw)
        self._store_seal(base | {"serial": serial, "sha256": sha, "chain": chain, "counts": self._counts(data),
                                 "pending": None, "time": round(time.time(), 3), "worktree": self.worktree,
                                 "how": how})

    # -------------------------------------------------------------- reading

    def _parse(self, raw: bytes) -> dict:
        data = json.loads(raw)
        if not isinstance(data, dict) or not all(isinstance(data.get(k, {}), dict)
                                                 for k in ("cases", "loose", "generators", "suites")):
            raise ValueError("not an exposure record")
        return data

    def _load(self) -> tuple[dict, dict]:
        """(records, what was found: {"state": "new" | "unsealed" | "sealed", "sha256", "serial", "chain", "counts",
        "seal"}). Raises Unreadable when the records cannot be located, read, parsed or trusted (class docstring):
        exposure is then UNKNOWN, never empty."""
        if self.error:
            raise Unreadable(self.error)
        seal = self._seal()
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            if seal is not None and None not in seal["accepted"]:
                raise Unreadable(f"the shared exposure records {self.path} are missing, but their seal (serial "
                                 f"{seal['serial']}, {_counted(seal.get('counts'))}, written by "
                                 f"{Path(str(seal.get('worktree') or '?')).name}) shows they existed; "
                                 + RECOVERY.format(slug=self.problem)) from None
            traces = self._traces()
            if traces:
                raise Unreadable(f"the shared exposure records {self.path} are missing, but quarantined copies beside "
                                 f"them ({', '.join(traces[:3])}) show they existed; "
                                 + RECOVERY.format(slug=self.problem)) from None
            return self._empty(), {"state": "new", "sha256": None, "serial": 0, "chain": (seal or {}).get("chain"),
                                   "counts": None, "seal": seal}
        except OSError as error:
            raise Unreadable(f"the shared exposure records {self.path} are unreadable ({type(error).__name__}: "
                             f"{error})") from error
        try:
            data = self._parse(raw)
        except ValueError as error:
            kept = self._quarantine(raw)
            raise Unreadable(f"the shared exposure records {self.path} are corrupt ({type(error).__name__}: "
                             f"{str(error)[:120]}); kept unchanged"
                             + (f", a copy quarantined at {kept}" if kept else "")
                             + "; repair them or reset them explicitly (Exposure.reset)") from error
        sha = hashlib.sha256(raw).hexdigest()
        serial = data.get("serial") if isinstance(data.get("serial"), int) else 0
        for key, value in self._empty().items():
            data.setdefault(key, value)
        found = {"sha256": sha, "serial": serial, "counts": self._counts(data), "seal": seal}
        if seal is None:
            if serial:
                raise Unreadable(f"the shared exposure records {self.path} were sealed (serial {serial}) but their "
                                 f"seal is missing (both copies): whether they are complete cannot be established; "
                                 + RECOVERY.format(slug=self.problem))
            return data, found | {"state": "unsealed", "chain": None}  # written before the seal: migrated under lock
        if sha in seal["accepted"]:
            return data, found | {"state": "sealed", "chain": seal["chains"].get(sha)}
        kept = self._quarantine(raw, "held")
        if serial < seal["serial"]:
            what = (f"are behind their seal (serial {serial or 'none'} against {seal['serial']}; "
                    f"{_counted(found['counts'])} against {_counted(seal.get('counts'))}): an older, emptied or "
                    "restored copy")
        else:
            what = (f"differ from their seal (serial {serial}, sealed at {seal['serial']}): changed outside "
                    "fora.suites (by hand, or by a worktree whose code does not keep the seal)")
        raise Unreadable(f"the shared exposure records {self.path} {what}; kept unchanged"
                         + (f", a copy held at {kept}" if kept else "") + "; " + RECOVERY.format(slug=self.problem))

    def _read(self) -> dict:
        """The records; an empty record only for a brand-new specification (no records, no seal, no quarantined
        copy). Raises Unreadable when they cannot be located, read, parsed or trusted (class docstring): exposure is
        then UNKNOWN (never empty), and the file is kept as it is with a copy beside it. Takes no lock (locked() and
        snapshot() do)."""
        return self._load()[0]

    def _unsealed(self) -> bool:
        """Records without any seal copy (written before the seal, or a seal lost): worth the exclusive lock."""
        return self.path.exists() and not any(p.exists() for p in self._seal_paths())

    def reset(self, *, why: str) -> dict:
        """Start new records in place of UNREADABLE ones (an explicit operator decision): corrupt, missing, behind or
        different from their seal, or with a lost or corrupt seal. Whatever the file found still holds (when it parses)
        is kept as the base, so nothing it knew is forgotten; corrupt or missing records start empty. The file found
        stays as a quarantined copy and the seal moves on from the highest serial seen (how: "reset"); the new
        record's "reset" (and the "resets" list) names the reason, the copy, the problem found and the old seal.
        Rebuild what was lost from run artefacts afterwards (import_history, Store.reconcile). Raises ValueError when
        the records are readable (there is nothing to reset)."""
        if self.error:
            raise Unreadable(self.error)
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "exposure.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                try:
                    self._load()
                except Unreadable as error:
                    problem = str(error)
                else:
                    raise ValueError(f"the shared exposure records {self.path} are readable: nothing to reset")
                raw = self.path.read_bytes() if self.path.is_file() else None
                kept = self._quarantine(raw) if raw is not None else None
                if raw is not None and kept is None:
                    raise Unreadable(f"no quarantined copy of {self.path} could be written: not reset")
                for path, seal, _ in self._seal_copies():  # an unusable seal copy is kept too, then replaced
                    if seal is None:
                        with contextlib.suppress(OSError):
                            shutil.copyfile(path, path.with_name(f"{path.name}.corrupt-{int(time.time())}"))
                try:
                    base = self._parse(raw) if raw is not None else None
                except ValueError:
                    base = None
                seals = [seal for _, seal, _ in self._seal_copies() if seal is not None]
                old = max(seals, key=lambda s: s["serial"]) if seals else None
                note = {"time": round(time.time(), 3), "why": str(why)[:300], "worktree": self.worktree,
                        "quarantined": str(kept) if kept else None, "problem": problem[:600],
                        "kept": self._counts(base) if base else None,
                        "seal": {k: old.get(k) for k in ("serial", "sha256", "counts", "time", "worktree")}
                        if old else None}
                data = self._empty() | {k: v for k, v in (base or {}).items() if k != "serial"}
                data["reset"] = note
                data["resets"] = [*(data.get("resets") or [])[-9:], note]
                found_serial = (base or {}).get("serial")
                floor = max([found_serial if isinstance(found_serial, int) else 0]
                            + [int(s["serial"]) + (1 if s.get("pending") else 0) for s in seals])
                # until the new records are in place the seal keeps vouching for the last version it sealed (never
                # for the file found), so an interrupted reset leaves the records UNKNOWN, as they were
                self._commit(data, old or {"serial": 0, "sha256": None}, how="reset", floor=floor)
                return data
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @contextlib.contextmanager
    def locked(self, write: bool):
        """The records under their lock (written back, with their seal moved on, when `write`). Raises Unreadable
        before anything is written when they cannot be read or trusted: such records are never replaced. Records
        written before the seal are sealed in place on first use (a read takes the exclusive lock once for it)."""
        if self.error:
            raise Unreadable(self.error)
        self.folder.mkdir(parents=True, exist_ok=True)
        with open(self.folder / "exposure.lock", "a+") as handle:
            exclusive = write or self._unsealed()
            fcntl.flock(handle, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                data, found = self._load()
                floor = int((found.get("seal") or {}).get("serial") or 0)
                if found["state"] == "unsealed" and exclusive and not write:
                    try:  # migration: the same records, sealed where they are (serial 1)
                        self._commit(data, found, how="migration", floor=floor)
                    except OSError:
                        pass  # readable as they are; the next write seals them
                yield data
                if write:
                    self._commit(data, found, how="migration" if found["state"] == "unsealed" else "write",
                                 floor=floor)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def peek(self) -> dict:
        """The records (Unreadable as _read) under a shared lock when their folder exists, creating nothing: for
        planning (import_history's dry run writes nothing)."""
        if self.error or not (self.folder / "exposure.lock").is_file():
            return self._read()
        with open(self.folder / "exposure.lock") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH)
            try:
                return self._read()
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def snapshot(self) -> dict:
        with self.locked(write=False) as data:
            return json.loads(json.dumps(data))


def _counted(counts: dict | None) -> str:
    """"N input(s), M suite(s)" of a seal's or a record's entry counts."""
    if not isinstance(counts, dict):
        return "counts unknown"
    return f"{counts.get('cases', 0)} input(s), {counts.get('suites', 0)} suite(s)"


def _note_case(data: dict, digest: tuple[str, str], *, role_: str, name: str | None, run: str | None,
               track: str | None, suite: str | None = None, generator: str | None = None,
               worktree: str | None = None, shared: bool = False, fingerprint: str | None = None) -> None:
    """Record one sighting of an input (a store's or the shared records' data). Shared rows never name a sealed
    case. `fingerprint` (generator_fingerprint of the generator's source) is kept on the generator's row."""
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
        if fingerprint and not lineage.get("fingerprint"):
            lineage["fingerprint"] = fingerprint
        if shared:
            _add(lineage, "worktrees", worktree)


def _unknown_why(unknown: str) -> str:
    """Why a scored case cannot be certified unseen while the shared exposure records are unreadable."""
    return (f"exposure unknown: {unknown}; whether its input or generator served training in another worktree cannot "
            "be established, so it is not certified as an independent scored case")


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


def _lineage(data: dict, version: str | None, fingerprint: str | None = None) -> str | None:
    """Why a generator version cannot make scored cases: it made TRAINING cases (here or in another worktree), or a
    generator with the same normalized source (`fingerprint`, generator_fingerprint: a cosmetic change) did (issue 09)."""
    if not version and not fingerprint:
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
    for source, where in ((data, "this worktree"), (data.get("_shared"), "the shared records")) if fingerprint else ():
        for other, row in sorted(((source or {}).get("generators") or {}).items()):
            if other == version or row.get("fingerprint") != fingerprint:
                continue
            used = sorted(set(row.get("roles") or []) & set(TRAINING_ROLES))
            if used:
                runs = ", ".join(r for r in (row.get("runs") or [])[:2] if r)
                trees = ", ".join(Path(w).name for w in (row.get("worktrees") or [])[:2] if w)
                return (f"related training variant: generator {version or '?'} is a cosmetic change of generator "
                        f"{other} (the same normalized source), which made {'/'.join(used)} cases ({where}"
                        + (f", worktree {trees}" if trees else "") + (f", run {runs}" if runs else "")
                        + "); a cosmetic change or a fresh seed alone does not establish independence")
    return None


def _suite_fingerprint(generator: dict | None) -> str | None:
    """The fingerprint of a suite's generator: recorded at freeze, else computed from its source file (issue 09)."""
    generator = generator or {}
    return generator.get("fingerprint") or _source_fingerprint(generator.get("path"), generator.get("version"))


def _distinct(generators) -> list[dict]:
    """The distinct generator descriptions (role, family, version, fingerprint), in order: no case name."""
    out: list[dict] = []
    for gen in generators:
        if gen not in out:
            out.append(dict(gen))
    return out


def _row_lineage(data: dict, record: dict, row: dict | None = None) -> str | None:
    """Why a suite case cannot be certified independent of training: its own generator (row["generator"], recorded
    by freeze(made_by=...)) or else the suite's made training cases (_lineage). Without a row: any of the suite's
    generators (the suite's own and every case's)."""
    gens = [row["generator"]] if row and row.get("generator") else (
        [record.get("generator") or {}] if row else
        [record.get("generator") or {}] + [r["generator"] for r in record.get("cases") or [] if r.get("generator")])
    for gen in gens:
        why = _lineage(data, (gen or {}).get("version"), _suite_fingerprint(gen))
        if why:
            return why
    return None


def _push_rows(local: dict, shared: dict, worktree: str | None) -> int:
    """Copy a store's case and generator rows into shared records where they are missing or incomplete
    (Store.reconcile): roles, runs, tracks, suites, generators, fingerprints and the worktree; names only for inputs
    that never held a sealed role. Returns the number of rows changed."""
    changed = 0
    for exact, row in (local.get("cases") or {}).items():
        target = shared["cases"].get(exact)
        before = json.dumps(target, sort_keys=True)
        if target is None:
            target = shared["cases"][exact] = {"loose": row.get("loose"), "roles": [], "names": [], "runs": [],
                                               "tracks": [], "suites": [], "first": row.get("first")}
        for field in ("roles", "runs", "tracks", "suites", "generators"):
            for value in row.get(field) or []:
                _add(target, field, value)
        roles = set(row.get("roles") or []) | set(target.get("roles") or [])
        if roles and not roles & set(SEALED_ROLES):
            for value in row.get("names") or []:
                _add(target, "names", value)
        _add(target, "worktrees", worktree)
        alias = bool(row.get("loose")) and row["loose"] not in shared["loose"]
        if alias:
            shared["loose"][row["loose"]] = exact
        changed += int(alias or json.dumps(target, sort_keys=True) != before)
    for version, row in (local.get("generators") or {}).items():
        target = shared["generators"].get(version)
        before = json.dumps(target, sort_keys=True)
        if target is None:
            target = shared["generators"][version] = {"roles": [], "runs": []}
        for field in ("roles", "runs", "families"):
            for value in row.get(field) or []:
                _add(target, field, value)
        if row.get("fingerprint") and not target.get("fingerprint"):
            target["fingerprint"] = row["fingerprint"]
        _add(target, "worktrees", worktree)
        changed += int(json.dumps(target, sort_keys=True) != before)
    return changed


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
        """(the shared records under their lock, why exposure is UNKNOWN): (None, None) when the store has none;
        (None, why) when they cannot be read (Unreadable): nothing is written to them then."""
        if self.shared is None:
            yield None, None
            return
        with contextlib.ExitStack() as stack:
            try:
                data, why = stack.enter_context(self.shared.locked(write)), None
            except Unreadable as error:
                data, why = None, str(error)
            yield data, why

    @contextlib.contextmanager
    def _locked(self, write: bool):
        """The store's data under its lock, with the shared records under theirs as data["_shared"] (None when the
        store has none or they are unreadable; then data["_unknown"] says why: exposure is UNKNOWN). Locks are always
        taken in this order (store, then shared), so two stores never deadlock."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with self._thread, open(self.folder / "store.lock", "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                data = self._read()
                with self._shared_locked(write) as (shared, unknown):
                    data["_shared"] = shared
                    if unknown:
                        data["_unknown"] = unknown
                    yield data
                    data.pop("_shared", None)
                    data.pop("_unknown", None)
                if write:
                    tmp = self.path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                    tmp.write_text(json.dumps(data, indent=1, default=str))
                    os.replace(tmp, self.path)
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def snapshot(self) -> dict:
        """The store's data; data["_shared"] holds the shared exposure records (or None), data["_unknown"] why they
        are unreadable (exposure UNKNOWN), when they are."""
        with self._locked(write=False) as data:
            return json.loads(json.dumps(data))

    # -------------------------------------------------------------- registration and overlap

    def _note(self, data: dict, digest: tuple[str, str], *, role_: str, name: str, run: str, track: str | None,
              suite: str | None = None, generator: str | None = None, fingerprint: str | None = None) -> None:
        _note_case(data, digest, role_=role_, name=name, run=run, track=track, suite=suite, generator=generator,
                   fingerprint=fingerprint)
        if data.get("_shared") is not None:
            _note_case(data["_shared"], digest, role_=role_, name=name, run=run, track=track, suite=suite,
                       generator=generator, worktree=self.worktree, shared=True, fingerprint=fingerprint)

    def register(self, cases: list[Case], *, run: str, track: str | None = None, role_: str | None = None,
                 generator: str | None = None) -> int:
        """Record the inputs of an unscored dataset (public, tiny, train, regression, stress) for the overlap
        checks, here and in the shared exposure records, with the version of the generator that made each case
        (`generator`, else generator_version()) and its normalized fingerprint (generator_fingerprint of the
        generator.py beside the dataset, when it holds that version; issue 09). Idempotent. Returns how many cases
        were readable."""
        rows = [(c, hashes(c.path)) for c in cases]
        rows = [(c, h) for c, h in rows if h]
        if not rows:
            return 0
        versions = {c.name: generator or generator_version(c) for c, _ in rows}
        prints = {c.name: _source_fingerprint(_generator_file(c), versions.get(c.name)) if versions.get(c.name)
                  else None for c, _ in rows}
        with self._locked(write=True) as data:
            for case, digest in rows:
                self._note(data, digest, role_=role_ or role(case), name=case.name, run=run, track=track,
                           generator=versions.get(case.name), fingerprint=prints.get(case.name))
        return len(rows)

    def reconcile(self) -> int:
        """Push every local case and generator row that is missing from, or incomplete in, the shared exposure
        records (issue 09), so that a training write made while they were unavailable (a store opened without them)
        is there before anything is compared or scored (honest, available). Returns the number of rows pushed; 0
        without shared records. Never raises: the shared records are an extra check."""
        if self.shared is None:
            return 0
        try:
            local = self.snapshot()
            if not _push_rows(local, local.pop("_shared", None) or self.shared._empty(), self.worktree):
                return 0  # nothing missing: the shared records are not rewritten
            with self.shared.locked(write=True) as shared:
                return _push_rows(local, shared, self.worktree)
        except Exception:  # noqa: BLE001 - never a reason to stop a comparison
            return 0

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
        track, suite or worktree), or every other case while the shared records are unreadable (exposure unknown)."""
        found = {}
        data = self.snapshot()
        for case in cases:
            digest = hashes(case.path)
            why = "unreadable instance" if digest is None else self._seen(data, digest)
            if not why and data.get("_unknown"):
                why = _unknown_why(data["_unknown"])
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
               purpose: str = "", made_by: dict[str, dict] | None = None) -> dict:
        """Check and freeze a suite before any contender runs it. Returns {"suite": record, "cases": [Case with
        expected["suite_id"]], "dropped": {name: why}}. Raises EmptySuite when no case survives (the rejected
        suite stays on record).

        The same checks for every suite kind, validation, adversarial validation and FINAL alike (review P1, 22
        December: a final suite used to skip the first two): a case whose generator (its version, or its normalized
        fingerprint: `generator["fingerprint"]`, else computed from `generator["path"]`) made training cases here or
        in another worktree is a related training variant and is dropped; while the shared exposure records are
        UNKNOWN no case is certified unseen; an input seen before under any role (exact or loose hash, any run, track
        or worktree) is dropped. `made_by` names the generator of the cases another generator made than `generator`
        (name -> {"role", "family", "version", "fingerprint" or "path"}; a C5 final suite's typical case comes from A5's
        ordinary generator): each case is checked against its own generator, recorded on its row (and, without the
        sealed name, on the shared suite record)."""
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
        fingerprint = _suite_fingerprint(generator)  # issue 09: a cosmetic change of a training generator is related
        others = {}  # case name -> its own generator (made_by), with its fingerprint
        for name, other in (made_by or {}).items():
            if isinstance(other, dict) and (other.get("version") or other.get("fingerprint") or other.get("path")):
                found = _suite_fingerprint(other)
                others[name] = {k: other.get(k) for k in ("role", "family", "version")} | (
                    {"fingerprint": found} if found else {})

        def maker(case: Case) -> tuple[str | None, str | None]:
            own = others.get(case.name)
            return (own.get("version"), own.get("fingerprint")) if own else (version, fingerprint)

        with self._locked(write=True) as data:
            lineage: dict[tuple, str | None] = {}  # (version, fingerprint) -> why it is related, or None
            unknown = data.get("_unknown")  # unreadable or untrusted shared records: fail closed, every suite kind
            kept, inside, names = [], set(), set()
            for case, digest, target in candidates:
                made = maker(case)
                if made not in lineage:
                    lineage[made] = _lineage(data, *made)
                if lineage[made]:  # the training distribution itself: a development test, never a scored or final one
                    dropped[case.name] = lineage[made]
                    continue
                if unknown:
                    dropped[case.name] = _unknown_why(unknown)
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
                      "sufficient": len(kept) >= minimum, "dropped": dropped,
                      "generator": dict(generator or {}) | ({"fingerprint": fingerprint} if fingerprint else {}),
                      "cases": [], "exposures": [], "retired": None, "bound": None, "disclosed": [], "defects": {}}
            if unknown:
                record["exposure_unknown"] = unknown
            out = []
            for case, digest, target in kept:
                extra = dict(info.get(case.name) or {})
                expected = dict(case.expected or {}) | {"suite_id": suite_id, "witness_objective": target}
                size = (extra.get("levels") or {}).get("size") if isinstance(extra.get("levels"), dict) else None
                if isinstance(size, (int, float)) and not isinstance(size, bool):  # plan task 8: results by scale
                    expected.setdefault("size_level", float(size))
                for key in ("checker_seconds", "checker_mb"):
                    if key not in extra and isinstance(expected.get(key), (int, float)):
                        extra[key] = expected[key]
                out.append(replace(case, expected=expected))
                record["cases"].append({
                    "name": case.name, "path": case.path, "kind": case.kind, "limit": case.time_limit,
                    "exact": digest[0], "loose": digest[1], "witness": expected.get("witness"),
                    "witness_objective": target, "expected": expected,
                    **{k: extra[k] for k in CASE_FIELDS if k in extra},
                    **({"generator": others[case.name]} if case.name in others else {})})
                made = maker(case)
                self._note(data, digest, role_=kind, name=case.name, run=run, track=track, suite=suite_id,
                           generator=made[0], fingerprint=made[1])
            if others:
                record["made_by"] = _distinct(others[n] for n in sorted(others))
            data["suites"][suite_id] = record
            self._share_suite(data, suite_id, kind=kind, run=run, track=track, created=now, status=record["status"],
                              generator={k: (generator or {}).get(k) for k in ("role", "family", "version")}
                              | {"fingerprint": fingerprint},
                              made_by=_distinct(others[n] for n in sorted(others)) if others else None,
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
        fresh suite. This worktree's missing shared writes are reconciled first (issue 09). While the shared records
        are unreadable (exposure unknown) no scored suite is handed out (nor rejected: it may serve once they are
        repaired), and the reason is noted on the suites held back."""
        self.reconcile()
        with self._locked(write=True) as data:
            rows = sorted((s for s in data["suites"].values() if s["kind"] == kind and s["run"] == run
                           and s.get("track") == track and s["status"] == "frozen"), key=lambda s: -s["created"])
            for record in rows:
                if record.get("bound") or self.used(record):
                    continue
                if kind in SCORED_KINDS and data.get("_unknown"):
                    record["held"] = {"time": round(time.time(), 3), "why": _unknown_why(data["_unknown"])[:600]}
                    continue
                clash = []
                related = _row_lineage(data, record) if kind in SCORED_KINDS else None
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
                record.pop("held", None)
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
    its generator never made training cases; while the shared records are unreadable (exposure unknown) none stays.
    Everything else of a scored kind is dropped, with the reason. Unscored kinds pass unchanged: nothing here can
    turn a training or regression case into a scored one."""
    kept, dropped = [], {}
    if store is not None:
        store.reconcile()  # issue 09: this worktree's missing shared writes go first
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
        elif data.get("_unknown"):
            why = _unknown_why(data["_unknown"])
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
            related = _row_lineage(data, record, next(r for r in record["cases"] if r["name"] == case.name
                                                      and r["exact"] == digest[0]))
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
        try:
            exposure.snapshot()
        except Unreadable as error:  # never written over: repaired or reset first
            report[slug] = f"skipped: {error}"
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
                                found = generator_fingerprint(code.read_text())  # issue 09
                                if found and not lineage.get("fingerprint"):
                                    lineage["fingerprint"] = found
            for version, row in (local.get("generators") or {}).items():
                lineage = shared["generators"].setdefault(version, {"roles": [], "runs": []})
                for field in ("roles", "runs"):
                    for value in row.get(field) or []:
                        _add(lineage, field, value)
                if row.get("fingerprint") and not lineage.get("fingerprint"):
                    lineage["fingerprint"] = row["fingerprint"]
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


# ----------------------------------------------------------------------- importing training history (issue 09)

HISTORY_MARKS = ("evolution", "research")  # a job.json below one of these belongs to the run folder above it


def _history_files(root: Path) -> list[tuple[Path, Path]]:
    """(file, run folder) of every archived search job (a job.json below evolution/ or research/ of a run, restarts
    included) and every run record (state.json) under root/runs, sorted; sealed a5_private folders are not entered."""
    runs = root / "runs"
    found = []
    for folder, subdirs, files in os.walk(runs):
        subdirs[:] = sorted(d for d in subdirs if d != "a5_private")
        here = Path(folder)
        if "state.json" in files:
            found.append((here / "state.json", here))
        if "job.json" in files:
            parts = (here / "job.json").relative_to(runs).parts
            marks = [i for i, part in enumerate(parts[:-1]) if part in HISTORY_MARKS]
            if marks and marks[0] > 0:
                found.append((here / "job.json", runs.joinpath(*parts[:marks[0]])))
    return sorted(found, key=lambda f: f[0].relative_to(runs).as_posix())


def _history_rows(root: Path) -> list[dict]:
    """Every case row of a worktree's archived jobs ("cases": [...]) and run records ("cases": {list: [...]})."""
    out = []
    for path, run_dir in _history_files(root):
        source = path.relative_to(root).as_posix()
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            out.append({"source": source, "error": f"unreadable record ({type(error).__name__})"})
            continue
        data = data if isinstance(data, dict) else {}
        cases = data.get("cases")
        if path.name == "state.json":
            listed = ([(key, c) for key, rows in sorted(cases.items()) if isinstance(rows, list) for c in rows]
                      if isinstance(cases, dict) else [])
        else:
            listed = [(None, c) for c in cases] if isinstance(cases, list) else []
        run = run_dir.relative_to(root / "runs").as_posix()
        slug = str(data.get("slug") or run.split("/")[0])
        out.append({"source": source, "run": run, "slug": slug, "rows": []})
        for key, case in listed:
            if isinstance(case, dict):
                out[-1]["rows"].append({"name": str(case.get("name") or ""), "kind": str(case.get("kind") or key or ""),
                                        "list": key, "path": str(case.get("path") or ""), "run_dir": run_dir})
    return out


def _reroot(root: Path, recorded: str, run_dir: Path) -> Path:
    """A recorded case path re-rooted under `root` (its part from runs/ on) when that file exists there (the records
    hold absolute paths into the original worktree), else under the record's own run folder (a run moved after it
    was recorded: the part after the run folder's name), else the recorded path itself (read only)."""
    path = Path(recorded)
    parts = path.parts
    for i, part in enumerate(parts):
        if part == "runs" and i + 1 < len(parts) and root.joinpath(*parts[i:]).is_file():
            return root.joinpath(*parts[i:])
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == run_dir.name and run_dir.joinpath(*parts[i + 1:]).is_file():
            return run_dir.joinpath(*parts[i + 1:])
    return path


def _dataset_generator(folder: Path, cache: dict) -> dict | None:
    """{version, fingerprint, family} of the generator.py of a dataset folder (family: generator.json "family" or
    "role", else the folder's name); None when the folder has none."""
    if folder not in cache:
        cache[folder] = None
        try:
            text = (folder / "generator.py").read_text()
        except (OSError, UnicodeDecodeError):
            return None
        try:
            meta = json.loads((folder / "generator.json").read_text())
        except (OSError, ValueError):
            meta = {}
        family = (meta.get("family") or meta.get("role")) if isinstance(meta, dict) else None
        cache[folder] = {"version": digest(text), "fingerprint": generator_fingerprint(text),
                         "family": str(family or folder.name)}
    return cache[folder]


def _apply_history(data: dict, items: list[dict]) -> dict:
    """Record imported training rows of one problem in shared records `data` (in order); sets each row's record and
    status. Idempotent: a recorded row changes nothing. Returns {"changed", "history", "generators"}."""
    history = data.setdefault("history", {})
    counts = {"changed": False, "history": 0, "generators": 0}
    first: dict[str, str] = {}
    now = round(time.time(), 3)
    for item in items:
        entry = item["entry"]
        exact, loose = entry["exact"], entry["loose"]
        key = exact if exact in data["cases"] else data["loose"].get(loose)
        duplicate = first.get(key) if key else None
        record = data["cases"].get(key) if key else None
        before = json.dumps(record, sort_keys=True)
        if record is None:
            key = exact
            record = data["cases"][exact] = {"loose": loose, "roles": [], "names": [], "runs": [], "tracks": [],
                                             "suites": [], "first": now}
        alias = loose not in data["loose"]
        data["loose"].setdefault(loose, key)
        _add(record, "roles", "train")
        _add(record, "runs", item["run"])
        _add(record, "worktrees", item["worktree"])
        if not set(record["roles"]) & set(SEALED_ROLES):
            _add(record, "names", entry["name"])
        made = [item["generator"]] if item["generator"] else []
        for gen in made:
            _add(record, "generators", gen["version"])
        for gen in made + item["possible"]:  # unresolved lineage: the run's training generators, conservatively
            lineage = data["generators"].get(gen["version"])
            was = json.dumps(lineage, sort_keys=True)
            if lineage is None:
                lineage = data["generators"][gen["version"]] = {"roles": [], "runs": []}
            _add(lineage, "roles", "train")
            _add(lineage, "runs", item["run"])
            _add(lineage, "worktrees", item["worktree"])
            _add(lineage, "families", gen["family"])
            if gen["fingerprint"] and not lineage.get("fingerprint"):
                lineage["fingerprint"] = gen["fingerprint"]
            counts["generators"] += int(json.dumps(lineage, sort_keys=True) != was)
        name = "|".join((item["worktree"], entry["source"], entry["name"]))
        if name not in history:
            history[name] = {"worktree": item["worktree"], "source": entry["source"], "name": entry["name"],
                             "exact": exact, "loose": loose, "record": key, "run": item["run"], "role": "train",
                             "spec": item["spec"], "spec_changed": item["spec_changed"], "generator": item["generator"],
                             "lineage": item["lineage"], "possible": item["possible"], "imported": now}
            if item.get("why"):
                history[name]["why"] = item["why"]
            counts["history"] += 1
        extended = alias or json.dumps(record, sort_keys=True) != before
        counts["changed"] = counts["changed"] or extended
        entry["record"] = key
        entry["status"] = (f"duplicate content of {duplicate}" if duplicate
                           else "added" if extended else "already recorded")
        first.setdefault(key, item["label"])
    counts["changed"] = bool(counts["changed"] or counts["history"] or counts["generators"])
    return counts


def import_history(settings, roots, *, problems: dict, worktree_label=None, dry_run: bool = False,
                   rebuild: str | None = None, log=print) -> dict:
    """Import the TRAINING roles of archived evolution and research jobs (restarts included) and surviving run records
    (state.json "cases") of worktree folders into the shared exposure records of each problem's CURRENT specification
    (issue 09). The roots are only read. Per training row: canonical and loose input hashes, role train, run
    "<slug>/<run>", worktree (`worktree_label`: one label, or one per root; default the root's resolved path),
    generator version, fingerprint and family, and a history entry keyed by (worktree, source file, case name) with
    the original specification (fora.registry.spec_digest of ROOT/data/problems/<slug>, flagged when it differs; else
    "unknown") and the lineage: "resolved" when a generator.py sits in the case folder or its parent, else
    "unresolved" (with the reason) and the run's own training generators (cases/train*/, cases/adversarial*/) are
    recorded as possible lineage with the train role. Sealed rows (validation, adversarial validation, stress, final)
    are counted and never named or imported. No input and no case file path enters the records. Recorded absolute
    paths are re-rooted under ROOT (their part from runs/ on) when that file exists, else read where recorded.
    Duplicate content shares one record; re-importing adds nothing; `dry_run` computes the full report and writes
    nothing. Records that are UNKNOWN (Unreadable: missing, emptied, rolled back, edited, corrupt or with a lost
    seal) are skipped, unless `rebuild` gives the operator's reason: they are then reset first (Exposure.reset, which
    keeps whatever the file found still holds) and the training rows are imported into them (review P1, 22 December:
    the rebuild from run artefacts; a dry run resets nothing and plans on what the reset would keep). Returns
    {"dry_run", "roots", "files": [per file totals], "rows": [per row], "totals", "rebuilt": {slug: the reset}}."""
    from fora import registry

    roots = [Path(r).resolve() for r in roots]
    labels = ([str(r) for r in roots] if worktree_label is None
              else [str(worktree_label)] if isinstance(worktree_label, str) else [str(x) for x in worktree_label])
    if len(labels) != len(roots):
        raise ValueError(f"{len(labels)} worktree label(s) for {len(roots)} root(s): give one per root")
    current = {slug: registry.spec_digest(p) for slug, p in problems.items() if p is not None}
    files, rows, pending, specs, cache = [], [], {}, {}, {}
    for root, label in zip(roots, labels):
        for record in _history_rows(root):
            stats = {"worktree": label, "source": record["source"], "slug": record.get("slug"), "run": record.get("run"),
                     "rows": 0, "training": 0, "records": set(), "added": 0, "already": 0, "duplicates": 0,
                     "unresolved": 0, "unreadable": 0, "sealed_skipped": 0, "not_training": 0, "skipped": 0}
            files.append(stats)
            if "error" in record:
                stats["error"] = record["error"]
                continue
            slug = record["slug"]
            for case in record["rows"]:
                stats["rows"] += 1
                if case["kind"] in SEALED_ROLES or (case["list"] or "") in SEALED_ROLES:
                    stats["sealed_skipped"] += 1  # evaluator-only: never named, never imported
                    continue
                entry = {"worktree": label, "source": record["source"], "name": case["name"], "kind": case["kind"],
                         "exact": None, "loose": None, "record": None, "status": None}
                rows.append(entry)
                if case["kind"] != TRAIN:
                    entry["status"] = "not a training row"
                    stats["not_training"] += 1
                    continue
                stats["training"] += 1
                if slug not in current:
                    entry["status"] = stats["why_skipped"] = "skipped: no problem data (no specification to key by)"
                    stats["skipped"] += 1
                    continue
                path = _reroot(root, case["path"], case["run_dir"]) if case["path"] else None
                found = hashes(path) if path else None
                if found is None:
                    entry["status"] = "unreadable"
                    stats["unreadable"] += 1
                    continue
                entry["exact"], entry["loose"] = found
                if (root, slug) not in specs:
                    try:
                        old = registry._problem(root / "data", slug)
                        specs[(root, slug)] = registry.spec_digest(old) if old is not None else "unknown"
                    except Exception:  # noqa: BLE001 - an unreadable old specification is "unknown"
                        specs[(root, slug)] = "unknown"
                spec = specs[(root, slug)]
                made = (_dataset_generator(path.parent, cache) or _dataset_generator(path.parent.parent, cache))
                item = {"entry": entry, "stats": stats, "slug": slug, "worktree": label, "run": record["run"],
                        "label": f"{Path(label).name}:{record['source']}#{case['name']}", "spec": spec,
                        "spec_changed": None if spec == "unknown" else spec != current[slug], "generator": made,
                        "lineage": "resolved" if made else "unresolved", "possible": []}
                if not made:
                    stats["unresolved"] += 1
                    item["why"] = (f"no generator.py in the case's dataset folder ({path.parent.name}) or its parent "
                                   f"({path.parent.parent.name}); the run's training generators are recorded instead")
                    cases_dir = case["run_dir"] / "cases"
                    folders = sorted(p for p in [*cases_dir.glob("train*"), *cases_dir.glob("adversarial*")]
                                     if p.is_dir())
                    item["possible"] = [g for g in (_dataset_generator(f, cache) for f in folders) if g]
                entry["lineage"] = item["lineage"]
                pending.setdefault(slug, []).append(item)
    written = {"history": 0, "generators": 0}
    rebuilt: dict[str, dict] = {}
    for slug, items in pending.items():
        exposure = Exposure.of(settings, slug, problems[slug])
        try:
            current_records = exposure.peek() if exposure is not None else None
        except Unreadable as error:  # never written over: repaired, or reset first (an explicit rebuild)
            if rebuild and not exposure.error and dry_run:
                current_records, why = exposure._empty(), None  # the plan; a reset keeps at least nothing
                rebuilt[slug] = {"why": str(rebuild)[:300], "problem": str(error)[:600], "dry_run": True}
            elif rebuild and not exposure.error:
                try:
                    reset = exposure.reset(why=f"rebuild from run artefacts: {rebuild}")["reset"]
                    current_records, why = exposure.peek(), None
                    rebuilt[slug] = {"why": str(rebuild)[:300], "reset": reset}
                    log(f"{slug}: exposure records reset for a rebuild ({str(error)[:200]})")
                except (Unreadable, ValueError, OSError) as failed:
                    exposure, why = None, f"skipped: {error}; the reset for a rebuild failed: {failed}"
            else:
                exposure, why = None, f"skipped: {error}"
        else:
            why = "skipped: no specification"
        if exposure is None:
            for item in items:
                item["entry"]["status"] = why
                item["stats"]["skipped"] += 1
            continue
        plan = _apply_history(current_records, items)  # on a copy: nothing is locked or written
        if plan["changed"] and not dry_run:
            with exposure.locked(write=True) as data:
                plan = _apply_history(data, items)
        for field in written:
            written[field] += plan[field]
        for item in items:
            stats, status = item["stats"], item["entry"]["status"]
            stats["records"].add((slug, item["entry"]["record"]))
            stats["added" if status == "added" else "already" if status == "already recorded" else "duplicates"] += 1
    distinct = set().union(*(f["records"] for f in files)) if files else set()
    counted = ("rows", "training", "added", "already", "duplicates", "unresolved", "unreadable", "sealed_skipped",
               "not_training", "skipped")
    totals = {"files": len(files), **{k: sum(f[k] for f in files) for k in counted}, "distinct": len(distinct),
              "history_added": written["history"], "generators_added": written["generators"]}
    for stats in files:
        stats["distinct"] = len(stats.pop("records"))
        if stats["training"]:
            log(f"{Path(stats['worktree']).name}:{stats['source']}: {stats['training']} training row(s) -> "
                f"{stats['distinct']} record(s), {stats['added']} added, {stats['duplicates']} duplicate(s), "
                f"{stats['unresolved']} unresolved lineage, {stats['unreadable']} unreadable"
                + (f", {stats['skipped']} skipped" if stats["skipped"] else "")
                + (f", {stats['sealed_skipped']} sealed skipped" if stats["sealed_skipped"] else ""))
    log(("dry run (nothing written): " if dry_run else "") + json.dumps(totals))
    return {"dry_run": dry_run, "roots": [{"root": str(r), "worktree": w} for r, w in zip(roots, labels)],
            "files": [f for f in files if f["rows"] or f.get("error")], "rows": rows, "totals": totals,
            "rebuilt": rebuilt}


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
    p_hist = sub.add_parser("import-history", help="import the training roles of archived jobs, restarts and run "
                            "records of worktree folders (read only) into the shared exposure records (issue 09)")
    p_hist.add_argument("roots", nargs="+", metavar="ROOT", help="a worktree folder holding runs/ (read only)")
    p_hist.add_argument("--dry-run", action="store_true", help="compute the full report and write nothing")
    p_hist.add_argument("--report", help="write the full report (every row) to this JSON file")
    p_hist.add_argument("--worktree", action="append", help="label of each ROOT, in order (default: its resolved path)")
    p_hist.add_argument("--rebuild", metavar="WHY", help="the operator's reason to reset UNKNOWN records (missing, "
                        "emptied, rolled back, edited, corrupt, lost seal) and rebuild them from these run artefacts")
    p_reset = sub.add_parser("reset-exposure", help="start new shared exposure records in place of UNREADABLE ones "
                             "(corrupt, missing, behind or different from their seal, lost seal): whatever the file "
                             "still holds is kept, the file stays as a quarantined copy, the seal moves on; refused "
                             "when they are readable. Rebuild what was lost with import-history --rebuild")
    p_reset.add_argument("slug")
    p_reset.add_argument("--why", required=True, help="the operator's reason (recorded in the new records)")
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    if args.command == "share":
        folder = Path(args.folder).resolve()
        problems = {p.parent.name: registry._problem(data_dir, p.parent.name) for p in folder.glob("*/store.json")}
        print(json.dumps(share(settings, folder, worktree=args.worktree,
                               problems={s: p for s, p in problems.items() if p is not None},
                               runs_dir=Path(args.runs).resolve() if args.runs else None), indent=2))
    elif args.command == "import-history":
        slugs = {p.parent.name for p in [*data_dir.glob("problems/*/problem.json"), *data_dir.glob("*/problem.json")]}
        problems = {s: registry._problem(data_dir, s) for s in sorted(slugs)}
        report = import_history(settings, args.roots, problems={s: p for s, p in problems.items() if p is not None},
                                worktree_label=args.worktree, dry_run=args.dry_run, rebuild=args.rebuild)
        if args.report:
            Path(args.report).write_text(json.dumps(report, indent=1, default=str))
    elif args.command == "reset-exposure":
        problem = registry._problem(data_dir, args.slug)
        if problem is None:
            raise SystemExit(f"{args.slug}: no problem data (no specification to key the records by)")
        try:
            print(json.dumps(Exposure.of(settings, args.slug, problem).reset(why=args.why)["reset"], indent=2))
        except (ValueError, Unreadable) as error:
            raise SystemExit(f"{args.slug}: {error}") from error


if __name__ == "__main__":
    main()
