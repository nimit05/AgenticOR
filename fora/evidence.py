"""Reuse of applicable verification evidence (reviewer item P2). Standard library only. Generic: nothing here names
a problem. Owner: five-fx4-repair.

Why: today's runs re-ran unchanged evidence again and again: the same candidate's C1 cases again at its C2, the same
solver bytes on the same regression cases in both tracks of a paired run and again in the final step's fallback
ranking (Hoffman's final ranking alone took 21 minutes).

The rule: a stored result of one case is reused ONLY when everything that decides it is identical, keyed on hashes:
  - the exact bytes of the composed solver (SHA-256 of the solve.py text that runs; never across different bytes),
  - the exact bytes of the case's input (SHA-256 of the instance file; the case's name does not matter),
  - the case's time limit,
  - the published checker's bytes (SHA-256; "none" without a checker),
  - the algorithm interpreter that runs both (its path, which names the locked environment), and
  - EVIDENCE_VERSION (bumped when the engine's notion of a result changes).
Only a measured, resource-independent outcome is stored (REUSABLE): ok and infeasible (the published checker's verdict
on a kept output file, which must exist), crash, no_output, invalid_json and too_large. A timeout, a memory kill, a host
sleep or a checker error is never stored: the next run measures again.

Store: `<runs>/<slug>/_evidence/<key[:2]>/<key>.json` (folder_of), one file per key, written once and atomically,
shared by the problem's runs, a paired run's two tracks and its final step (all of them run under the same runs
folder). Each file keeps the result row, the kept solution's path and where it came from ("origin": run, candidate,
label, saved report). The evidence trail: evaluate() returns, for every reused row, that origin plus the key, and the
coordinator writes it into the report it saves (`"reused": {case: {...}}`); the reused solution and log files are
copied into the new run's kept folder.

Never used for a release check (C5 is a clean rerun of the exact package), a comparison's repeated runs (their spread
is the noise estimate) or anything that measures time as a quantity; the coordinator opts in per call (C1, C2, the
feasibility-repair line, the repair check and ablations, the guaranteed chain's constructions and fallback ranking).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

from fora.types import CRASH, INFEASIBLE, INVALID_JSON, NO_OUTPUT, OK, TOO_LARGE, Case, Report, RunResult

EVIDENCE_VERSION = 1
FOLDER = "_evidence"
REUSABLE = frozenset({OK, INFEASIBLE, CRASH, NO_OUTPUT, INVALID_JSON, TOO_LARGE})
WITH_OUTPUT = frozenset({OK, INFEASIBLE})  # outcomes judged on a kept output file: the file must still exist


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _file_sha(path) -> str | None:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def folder_of(settings, slug: str) -> Path:
    """The problem's evidence store: <runs>/<slug>/_evidence (shared by its runs, tracks and final step)."""
    return Path(settings.runs_dir) / slug / FOLDER


class Store:
    """The evidence store of one problem, for one interpreter and one published checker."""

    def __init__(self, folder: Path | str, *, python: str, checker: str | None):
        self.folder = Path(folder)
        self.python = str(python)
        self.checker = (_file_sha(checker) or "unreadable") if checker else "none"
        self._contents: dict[tuple, str | None] = {}

    def content(self, path: str) -> str | None:
        """SHA-256 of an input file's bytes, memoized by path, size and modification time."""
        try:
            stat = Path(path).stat()
        except OSError:
            return None
        memo = (str(path), stat.st_size, stat.st_mtime_ns)
        if memo not in self._contents:
            self._contents[memo] = _file_sha(path)
        return self._contents[memo]

    def key(self, source_sha: str, case: Case) -> str | None:
        content = self.content(case.path)
        if content is None or not source_sha:
            return None
        material = [EVIDENCE_VERSION, source_sha, content, int(case.time_limit), self.checker, self.python]
        return hashlib.sha256(json.dumps(material).encode()).hexdigest()

    def _path(self, key: str) -> Path:
        return self.folder / key[:2] / f"{key}.json"

    def get(self, source_sha: str, case: Case) -> dict | None:
        """{"row": RunResult fields, "origin": {...}, "key"} of a stored result that applies, else None. A stored
        output-judged result whose kept output file is gone does not apply."""
        key = self.key(source_sha, case)
        if key is None:
            return None
        try:
            data = json.loads(self._path(key).read_text())
        except (OSError, ValueError):
            return None
        row = data.get("row") if isinstance(data, dict) else None
        if not isinstance(row, dict) or row.get("status") not in REUSABLE or data.get("source") != source_sha:
            return None
        if row.get("status") in WITH_OUTPUT and not (row.get("solution") and Path(row["solution"]).is_file()):
            return None
        return {"row": row, "origin": dict(data.get("origin") or {}), "key": key}

    def put(self, source_sha: str, case: Case, row: RunResult, origin: dict) -> bool:
        """Store one result (written once; an existing file is kept). False when the outcome is not reusable."""
        if row.status not in REUSABLE or not row.measured:
            return False
        if row.status in WITH_OUTPUT and not (row.solution and Path(row.solution).is_file()):
            return False
        key = self.key(source_sha, case)
        if key is None:
            return False
        path = self._path(key)
        if path.is_file():
            return False
        data = {"version": EVIDENCE_VERSION, "key": key, "source": source_sha, "input": self.content(case.path),
                "time_limit": int(case.time_limit), "checker": self.checker, "python": self.python,
                "case": case.name, "row": row.to_dict(), "origin": dict(origin)}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(data, default=str))
            os.replace(tmp, path)
        except OSError:
            return False
        return True


def _adopt(row: dict, case: Case, keep: Path | None) -> RunResult:
    """A stored row as this case's result: the case's own name and kind; the kept solution and log copied into
    `keep` (the new run's folder), so the evidence stays readable where this run records it."""
    fields = {f.name for f in dataclasses.fields(RunResult)}
    result = RunResult(**{k: v for k, v in row.items() if k in fields})
    result = dataclasses.replace(result, case=case.name, kind=case.kind)
    if keep is not None:
        keep = Path(keep)
        try:
            keep.mkdir(parents=True, exist_ok=True)
            if result.solution and Path(result.solution).is_file():
                target = keep / f"{case.name}.json"
                if Path(result.solution).resolve() != target.resolve():
                    shutil.copyfile(result.solution, target)
                result = dataclasses.replace(result, solution=str(target))
                log = Path(row["solution"]).with_suffix(".log")
                if log.is_file() and log.resolve() != (keep / f"{case.name}.log").resolve():
                    shutil.copyfile(log, keep / f"{case.name}.log")
        except OSError:
            pass
    return result


def evaluate(source: str, cases: list[Case], *, store: Store | None, run, origin: dict,
             keep: Path | None = None) -> tuple[Report, dict[str, dict]]:
    """Results of `source` on `cases` (case order): stored results that apply are reused, the rest run through
    `run(cases_to_run) -> Report` (the engine) and are stored with `origin` ({"run", "candidate", "label",
    "report"}). Returns (report, reused) where reused = {case name: {"from": origin of the stored result, "key"}}.
    Without a store everything runs."""
    source_sha = sha256_text(source)
    rows: list[RunResult | None] = [None] * len(cases)
    reused: dict[str, dict] = {}
    todo: list[int] = []
    for index, case in enumerate(cases):
        hit = store.get(source_sha, case) if store is not None else None
        if hit is None:
            todo.append(index)
            continue
        rows[index] = _adopt(hit["row"], case, keep)
        reused[case.name] = {"from": hit["origin"], "key": hit["key"]}
    if todo:
        report = run([cases[i] for i in todo])
        for index, result in zip(todo, report.results):
            rows[index] = result
            if store is not None:
                store.put(source_sha, cases[index], result, origin)
    return Report([r for r in rows if r is not None]), reused
