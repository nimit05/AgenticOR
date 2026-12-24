"""Reuse of reproducible verification evidence (reviewer item P2; plan task 7). Standard library only (with
fora.engine's constants). Generic: nothing here names a problem. Owner: five-fx4-repair.

Why: today's runs re-ran unchanged evidence again and again: the same candidate's C1 cases again at its C2, the same
solver bytes on the same regression cases in both tracks of a paired run and again in the final step's fallback
ranking (Hoffman's final ranking alone took 21 minutes).

The rule: a stored result of one case is reused ONLY when everything its judged outcome depends on is identical. The
key (EVIDENCE_VERSION 2) is the SHA-256 of the canonical `material`, every field a full SHA-256 or a number:
  - "source": the exact bytes of the composed solver that runs (never across different bytes),
  - "seed": the seed the run passes to solve() (None: unseeded),
  - "input": the case input's raw bytes, read at use (never memoized: a rewritten file is seen at once; the case's
    name does not matter),
  - "time_limit": the case's limit,
  - "checker": the published checker's bytes ("unreadable"; fora.registry.checker_digest), or without one the version
    of the independent judge (fora.recompute.Judge.version; "none" without either),
  - "environment": the algorithm interpreter and its environment (environment(): the interpreter's path, the binary
    it resolves to with its size and modification time, its pyvenv.cfg, the nearest requirements.lock, the installed
    distributions, the operating system and machine),
  - "settings": the canonical run settings (run_settings(): the problem name the solver is told, concurrent case runs,
    the sandbox's memory, open files and answer limit, the environment variables of the solver's process, the
    checker's runner, timeout and memory, the violation lines kept in a message, the host-sleep rule, and the bytes
    of fora/engine.py and fora/infra_checkrun.py),
  - "version": EVIDENCE_VERSION (bumped when the store's notion of a result changes).
A version-1 record (keyed on bytes, input, limit, checker and interpreter path only) is never read again; it stays on
disk.

Stored: only a measured, resource-independent outcome (REUSABLE): ok, infeasible, invalid_json and too_large (JUDGED:
decided by the bytes of the output file, so the row must carry the judged output's length and SHA-256 and its kept copy
must still match them), crash and no_output. A timeout, a memory kill, a host sleep or a checker error is never stored,
nor a result whose input, checker, environment or run settings changed while it ran (the material is computed again
after the run).

Adopted only after verification (Store.lookup): the record parses, its own seal (the SHA-256 of its content) matches,
its version, key and every material field equal the ones computed now, its outcome is reusable and, for a JUDGED row,
the kept output still has the recorded length and SHA-256; the copy made into the new run's folder is checked again.
Anything else (missing, corrupt, changed or unverifiable evidence) is a miss with its reason: the case runs again and
the fresh result replaces the stale record, which is kept beside it (`<key>.stale-<n>.json`) and named in the new
record's "supersedes" (file, reason, original origin and time). A verified record is never overwritten.

Store: `<runs>/<slug>/_evidence/<key[:2]>/<key>.json` (folder_of), one file per key, written atomically, shared by the
problem's runs, a paired run's two tracks and its final step (all of them run under the same runs folder). Each record
keeps the result row (with the kept solution's path), its material and what it summarizes ("detail": the
environment and run settings themselves), where it came from ("origin": run, candidate, label, saved report), when
("stored") and its seal. The trail: a reused row is never stored again, so every reuse names the run that MEASURED
it; evaluate() returns, for every reused row, that origin, the key and the verified output SHA-256, the coordinator
writes it into the report it saves (`"reused": {case: {...}}`), and each adoption is appended to
`<key>.trail.jsonl` beside the record.

Never used for a release check (C5 is a clean rerun of the exact package), a comparison's repeated runs (their spread
is the noise estimate), a timing reference, a review's approval or anything that measures time as a quantity; the
coordinator opts in per call (C1, C2, the feasibility-repair line, the repair check and ablations, the guaranteed
chain's constructions and fallback ranking).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

from fora.types import CRASH, INFEASIBLE, INVALID_JSON, NO_OUTPUT, OK, TOO_LARGE, Case, Report, RunResult

EVIDENCE_VERSION = 2
FOLDER = "_evidence"
REUSABLE = frozenset({OK, INFEASIBLE, CRASH, NO_OUTPUT, INVALID_JSON, TOO_LARGE})
JUDGED = frozenset({OK, INFEASIBLE, INVALID_JSON, TOO_LARGE})  # decided by the output file's bytes: kept and verified
WITH_OUTPUT = JUDGED  # the earlier name


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _file_sha(path) -> str | None:
    """SHA-256 of a file's raw bytes, read now; None when it cannot be read."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except (OSError, TypeError):
        return None


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _digest(value) -> str:
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _seal(data: dict) -> str:
    """The digest of a record's content (everything but the seal itself)."""
    return _digest({k: v for k, v in data.items() if k != "seal"})


def folder_of(settings, slug: str) -> Path:
    """The problem's evidence store: <runs>/<slug>/_evidence (shared by its runs, tracks and final step)."""
    return Path(settings.runs_dir) / slug / FOLDER


def environment(python: str) -> dict:
    """The algorithm interpreter and its environment, as far as a stat and a directory listing can tell: the path
    given, the binary it resolves to (size and modification time), the venv's pyvenv.cfg, the nearest
    requirements.lock (in or beside the venv, as the toolkit's environments keep it), the installed distributions
    (*.dist-info names carry their versions), the operating system and the machine."""
    path = Path(str(python))
    real = os.path.realpath(str(python))
    try:
        stat = os.stat(real)
        binary = [stat.st_size, stat.st_mtime_ns]
    except OSError:
        binary = None
    venv = path.parent.parent  # <venv>/bin/python
    lock = next((p for p in (venv / "requirements.lock", venv.parent / "requirements.lock") if p.is_file()), None)
    try:
        packages = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    except OSError:
        packages = []
    return {"python": str(python), "real": real, "binary": binary, "pyvenv": _file_sha(venv / "pyvenv.cfg"),
            "lock": _file_sha(lock) if lock else None, "packages": _digest(packages) if packages else None,
            "host": [platform.system(), platform.machine()]}


def _code() -> dict:
    """The bytes of the engine that runs a case and of the checker's runner (a change to either can change a verdict)."""
    from fora import engine

    return {"engine": _file_sha(engine.__file__), "checkrun": _file_sha(engine.CHECK_RUNNER)}


def run_settings(*, slug: str | None, workers: int | None) -> dict:
    """The canonical run settings of fora.engine.evaluate besides the solver, input, limit, checker and interpreter:
    the problem name the solver is told, the concurrent case runs (they share the machine), the sandbox (memory,
    open files, the answer limit), the solver process's environment (fora.engine.candidate_env with the interpreter
    and folders as placeholders: they are keyed apart or differ per run), the checker's runner, timeout and memory,
    the violation lines a message keeps, the host-sleep rule and the engine's own bytes."""
    from fora import engine

    env = engine.candidate_env("<python>/python", str(slug or ""), 0, Path("<home>"))
    env.pop("SANDBOX_TIMEOUT_S", None)  # the time limit is a field of its own
    return {"slug": slug, "workers": None if workers is None else int(workers), "memory_mb": engine.MEMORY_MB,
            "max_open_files": engine.MAX_OPEN_FILES, "max_solution_bytes": engine.MAX_SOLUTION_BYTES,
            "exit_allowance_s": engine.EXIT_ALLOWANCE_S, "env": env, "checker_timeout_s": engine.CHECKER_TIMEOUT_S,
            "checker_memory_mb": engine.CHECKER_MEMORY_MB,
            "violations": [engine.MAX_VIOLATIONS, engine.MAX_VIOLATION_CHARS],
            "host_sleep": [engine.HOST_SLEEP_S, engine.HOST_SLEEP_RERUNS], "code": _code()}


def judged_output(row: dict) -> str | None:
    """Why a row's judged output cannot be verified now (None: verified, or an outcome not decided by an output file).
    The kept copy must exist with exactly the length and SHA-256 the engine recorded of the output it judged."""
    if row.get("status") not in JUDGED:
        return None
    path, sha, size = row.get("solution"), row.get("output_sha256"), row.get("output_bytes")
    if not path or not isinstance(sha, str) or isinstance(size, bool) or not isinstance(size, int):
        return "the judged output's length and SHA-256 were not recorded (unverifiable)"
    try:
        actual = Path(path).stat().st_size
    except OSError:
        return "the kept output is missing"
    if actual != size:
        return f"the kept output's length changed ({size} -> {actual} bytes)"
    if _file_sha(path) != sha:
        return "the kept output's SHA-256 changed"
    return None


class Store:
    """The evidence store of one problem: one interpreter, one published checker, one set of run settings."""

    def __init__(self, folder: Path | str, *, python: str, checker, slug: str | None = None,
                 workers: int | None = None, settings: dict | None = None):
        self.folder = Path(folder)
        self.python = str(python)
        self.checker_path = checker
        self.slug, self.workers = slug, workers
        self._settings = settings  # canonical run settings given by the caller; else run_settings()
        self.stale: list[dict] = []  # misses on records that existed but did not verify: {"key", "case", "why"}

    def context(self) -> dict:
        """What every key of this store shares, computed now: the checker version and the digests of the environment
        and the run settings ("detail" keeps the latter two themselves for the record)."""
        env = environment(self.python)
        settings = self._settings if self._settings is not None else run_settings(slug=self.slug, workers=self.workers)
        if callable(self.checker_path):
            checker = "judge:" + self.checker_path.version()
        else:
            checker = (_file_sha(self.checker_path) or "unreadable") if self.checker_path else "none"
        return {"checker": checker, "environment": _digest(env), "settings": _digest(settings),
                "detail": {"environment": env, "settings": settings}}

    def material(self, source_sha: str, case: Case, *, seed: int | None = None,
                 context: dict | None = None) -> dict | None:
        """The key's material (module docstring); None when the input cannot be read or there is no source."""
        content = _file_sha(case.path)
        if content is None or not source_sha:
            return None
        context = context or self.context()
        return {"version": EVIDENCE_VERSION, "source": source_sha, "seed": None if seed is None else int(seed),
                "input": content, "time_limit": int(case.time_limit), "checker": context["checker"],
                "environment": context["environment"], "settings": context["settings"]}

    def key(self, source_sha: str, case: Case, *, seed: int | None = None, context: dict | None = None) -> str | None:
        material = self.material(source_sha, case, seed=seed, context=context)
        return None if material is None else _digest(material)

    def path_of(self, key: str) -> Path:
        return self.folder / key[:2] / f"{key}.json"

    def _verify(self, path: Path, key: str, material: dict) -> dict | str:
        """The record at `path` when it verifies against `key` and `material`, else why not."""
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            return "the record is corrupt (unreadable or not JSON)"
        if not isinstance(data, dict):
            return "the record is corrupt (not an object)"
        if data.get("seal") != _seal(data):
            return "the record does not match its own seal (edited or damaged)"
        if data.get("version") != EVIDENCE_VERSION or data.get("key") != key:
            return "the record is of another version or key"
        stored = data.get("material") if isinstance(data.get("material"), dict) else {}
        changed = [name for name in material if stored.get(name) != material[name]]
        if changed:
            return f"its {', '.join(changed)} changed"
        row = data.get("row")
        if not isinstance(row, dict) or row.get("status") not in REUSABLE:
            return "the stored outcome is not reusable"
        return judged_output(row) or data

    def lookup(self, source_sha: str, case: Case, *, seed: int | None = None,
               context: dict | None = None) -> tuple[dict | None, str]:
        """(hit, why): hit = {"row", "origin", "key", "output_sha256", "stored"} of a stored result that verifies
        (module docstring), else None with the reason ("absent" when nothing was stored)."""
        material = self.material(source_sha, case, seed=seed, context=context)
        if material is None:
            return None, "the input cannot be read"
        key = _digest(material)
        path = self.path_of(key)
        if not path.is_file():
            return None, "absent"
        verdict = self._verify(path, key, material)
        if isinstance(verdict, str):
            self.stale.append({"key": key, "case": case.name, "why": verdict})
            return None, verdict
        row = verdict["row"]
        return {"row": row, "origin": dict(verdict.get("origin") or {}), "key": key,
                "output_sha256": row.get("output_sha256"), "stored": verdict.get("stored")}, "verified"

    def get(self, source_sha: str, case: Case, *, seed: int | None = None, context: dict | None = None) -> dict | None:
        """lookup() without the reason."""
        return self.lookup(source_sha, case, seed=seed, context=context)[0]

    def _retire(self, path: Path, why: str) -> dict:
        """Move a stale record aside (kept, never read for reuse); what the new record says it supersedes."""
        try:
            old = json.loads(path.read_text())
            old = old if isinstance(old, dict) else {}
        except (OSError, ValueError):
            old = {}
        n = 1
        while path.with_name(f"{path.stem}.stale-{n}.json").exists():
            n += 1
        target: Path | None = path.with_name(f"{path.stem}.stale-{n}.json")
        try:
            os.replace(path, target)
        except OSError:
            target = None
        return {"file": target.name if target else None, "why": why, "origin": old.get("origin"),
                "stored": old.get("stored")}

    def put(self, source_sha: str, case: Case, row: RunResult, origin: dict, *, seed: int | None = None,
            material: dict | None = None) -> bool:
        """Store one result. False when the outcome is not reusable, its judged output cannot be verified, the material
        computed now differs from `material` (what was keyed before the run: something changed while it ran), or a
        record that verifies is already stored (written once). A stored record that no longer verifies is replaced
        and kept aside (refreshed)."""
        if row.status not in REUSABLE or not row.measured:
            return False
        if judged_output(row.to_dict()) is not None:
            return False
        context = self.context()
        now = self.material(source_sha, case, seed=seed, context=context)
        if now is None or (material is not None and now != material):
            return False
        key = _digest(now)
        path = self.path_of(key)
        supersedes = []
        if path.exists():
            verdict = self._verify(path, key, now)
            if not isinstance(verdict, str):
                return False
            supersedes.append(self._retire(path, verdict))
        data = {"version": EVIDENCE_VERSION, "key": key, "material": now, "detail": context["detail"],
                "case": case.name, "row": row.to_dict(), "origin": dict(origin), "stored": time.time()}
        if supersedes:
            data["supersedes"] = supersedes
        data = json.loads(json.dumps(data, default=str))  # the seal covers exactly what a reader will load
        data["seal"] = _seal(data)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data))
            os.replace(tmp, path)
        except OSError:
            return False
        return True

    def trail(self, key: str, entry: dict) -> None:
        """Append one adoption of `key` to its trail (`<key>.trail.jsonl`; best effort, never read for reuse)."""
        try:
            with self.path_of(key).with_suffix(".trail.jsonl").open("a") as handle:
                handle.write(json.dumps(entry, default=str) + "\n")
        except OSError:
            pass


def _adopt(row: dict, case: Case, keep: Path | None) -> RunResult | None:
    """A stored row as this case's result: the case's own name and kind; the kept solution and log copied into
    `keep` (the new run's folder), so the evidence stays readable where this run records it. None when the copy
    cannot be made or does not match the judged output (the case then runs again)."""
    fields = {f.name for f in dataclasses.fields(RunResult)}
    result = RunResult(**{k: v for k, v in row.items() if k in fields})
    result = dataclasses.replace(result, case=case.name, kind=case.kind)
    if keep is None or not (result.solution and Path(result.solution).is_file()):
        return result
    keep = Path(keep)
    try:
        keep.mkdir(parents=True, exist_ok=True)
        target = keep / f"{case.name}.json"
        if Path(result.solution).resolve() != target.resolve():
            shutil.copyfile(result.solution, target)
        result = dataclasses.replace(result, solution=str(target))
        log = Path(row["solution"]).with_suffix(".log")
        if log.is_file() and log.resolve() != (keep / f"{case.name}.log").resolve():
            shutil.copyfile(log, keep / f"{case.name}.log")
    except OSError:
        return None
    if judged_output(result.to_dict()) is not None:
        return None
    return result


def evaluate(source: str, cases: list[Case], *, store: Store | None, run, origin: dict,
             keep: Path | None = None, seed: int | None = None) -> tuple[Report, dict[str, dict]]:
    """Results of `source` on `cases` (case order): stored results that verify are reused, the rest run through
    `run(cases_to_run) -> Report` (the engine) and are stored with `origin` ({"run", "candidate", "label", "report"}).
    `seed`: the seed the run passes to solve() (part of the key). Returns (report, reused) where reused = {case name:
    {"from": origin of the stored result, "key", "output_sha256"}}. Without a store everything runs."""
    source_sha = sha256_text(source)
    context = store.context() if store is not None else None
    rows: list[RunResult | None] = [None] * len(cases)
    reused: dict[str, dict] = {}
    todo: list[int] = []
    for index, case in enumerate(cases):
        hit = store.get(source_sha, case, seed=seed, context=context) if store is not None else None
        adopted = _adopt(hit["row"], case, keep) if hit is not None else None
        if adopted is None:
            todo.append(index)
            continue
        rows[index] = adopted
        reused[case.name] = {"from": hit["origin"], "key": hit["key"], "output_sha256": hit["output_sha256"]}
        store.trail(hit["key"], {k: origin.get(k) for k in ("run", "candidate", "label", "report")}
                    | {"case": case.name, "time": time.time()})
    if todo:
        keyed = {i: store.material(source_sha, cases[i], seed=seed, context=context) for i in todo} \
            if store is not None else {}
        report = run([cases[i] for i in todo])
        for index, result in zip(todo, report.results):
            rows[index] = result
            if store is not None and keyed.get(index) is not None:
                store.put(source_sha, cases[index], result, origin, seed=seed, material=keyed[index])
    return Report([r for r in rows if r is not None]), reused
