"""Failure history: what earlier attempts on a problem learned (reviewer item P1-c). Standard library only.
Generic: nothing here names a problem. Owner: five-fx4-repair.

Why: when A2 switched method or built afresh "from formulation v1", every new build started without the lessons of
the earlier failures, and a later run of the same problem started from nothing again. Today's runs failed the same
two or three blocking regression cases with every method, every repair and every fresh build.

What is kept: one ENTRY per candidate the coordinator evaluates on development cases (C1, C2, the feasibility-repair
line of P1-a, the failure-driven repair check), appended to the track's history file `<run>/failure-history.json`
(FILE). An entry names the run, the registry key id (problem, specification, checker, environment), the stage and its
label, the candidate id and the SHA-256 of its composed bytes, the method, how the candidate was made ("build",
"rebuild" (a fresh build from the reviewed model), "repair", "revision", "feasibility repair", "construction"), its
parent, the formulation version, the visible failing cases (name, kind, failure class, whether the case is a
known-feasible blocking case, the checker's first message line, the input's SHA-256 prefix and size, run seconds and
limit) and WHAT WAS TRIED: A2's notes on the candidate and the review's diagnosis of the failures (A5's hypotheses).
Only cases an author may see are recorded (public, tiny, train, regression: the coordinator filters by its shareable
names); sealed stress, validation and final cases never enter the history.

Earlier runs (persistence): the first time a run touches its history, the entries of the EARLIER runs of the same
problem and registry key (`<runs>/<slug>/*/failure-history.json` and the tracks' `<runs>/<slug>/*/*/...`, newest
`runs` run folders, bounded) are copied into the file's "earlier" list, so the prompts of this run read one file.
A track of a paired run never reads its sibling tracks of the same paired run (the experiment's tracks stay
independent while they run); it reads earlier runs only.

Disclosed registry diagnostics (plan task 2): hashes that never had a fora failure history of their own (archived and
legacy solvers, the earlier pipeline's submissions) still left disclosed evidence in the shared registry: their
failed_by records on its regression suite (case, failure class, the checker's first line or the recorded why). The
coordinator turns them into entries (how "registry record") kept in the file's "registry" list (set_registry: replaced
as a whole at every phase start, so a restart refreshes them and never duplicates one); a paired track never takes the
records its open sibling track wrote.

Who reads it: section(run_dir, consumer) renders a bounded summary (CHARS characters at most) for A2's build, repair,
construction and feasibility-repair prompts and for A1's formulation revisions; the coordinator's feasibility trigger
(P1-a) counts the distinct solver hashes that failed each blocking case (defeats()).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

FILE = "failure-history.json"
VERSION = 1
CHARS = 3500  # the prompt section's bound (A2's and A1's prompts carry it on every call)
MAX_ENTRIES = 200  # entries kept per run file (oldest dropped first)
MAX_EARLIER = 60  # entries copied from earlier runs
MAX_FAILURES = 12  # failing cases kept per entry
MESSAGE = 240  # characters of the checker's first message line kept per failure
TRIED = 400  # characters of A2's notes kept per entry
DIAGNOSIS = 300  # characters per review hypothesis kept (at most three per entry)
CASES_SHOWN = 6  # cases listed in the summary's "keep failing" block
ATTEMPTS_SHOWN = 8  # attempts listed in the summary


def _now() -> float:
    return round(time.time(), 3)


def path_of(run_dir: Path | str) -> Path:
    return Path(run_dir) / FILE


def _read(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    os.replace(tmp, path)


def load(run_dir: Path | str) -> dict:
    """The run's history file: {"version", "key_id", "entries": [...], "earlier": [...], "earlier_from": [...]}."""
    data = _read(path_of(run_dir))
    data.setdefault("version", VERSION)
    data.setdefault("entries", [])
    data.setdefault("earlier", [])
    data.setdefault("registry", [])
    return data


def entries(run_dir: Path | str, *, earlier: bool = True) -> list[dict]:
    """This run's entries (oldest first), preceded by the registry's disclosed diagnostics and the earlier runs'
    entries when `earlier`."""
    data = load(run_dir)
    own = [e for e in data["entries"] if isinstance(e, dict)]
    before = [e for e in [*data["registry"], *data["earlier"]] if isinstance(e, dict)]
    return (before + own) if earlier else own


def set_registry(run_dir: Path | str, items: list[dict]) -> int:
    """Replace the file's "registry" list (the disclosed registry diagnostics, module docstring); idempotent. Returns
    the number kept. Never raises."""
    try:
        data = load(run_dir)
        rows = [dict(e) for e in items if isinstance(e, dict)][-MAX_EARLIER:]
        if data.get("registry") != rows:
            data["registry"] = rows
            _write(path_of(run_dir), data)
        return len(rows)
    except Exception:  # noqa: BLE001
        return 0


def record(run_dir: Path | str, entry: dict) -> None:
    """Append one entry (bounded to MAX_ENTRIES). Never raises: the history is an aid, not evidence a gate needs."""
    try:
        path = path_of(run_dir)
        data = load(run_dir)
        entry = dict(entry)
        entry.setdefault("time", _now())
        data["entries"] = [*data["entries"], entry][-MAX_ENTRIES:]
        if entry.get("key_id") and not data.get("key_id"):
            data["key_id"] = entry["key_id"]
        _write(path, data)
    except Exception:  # noqa: BLE001
        pass


def import_earlier(run_dir: Path | str, runs_dir: Path | str, slug: str, *, key_id: str | None, runs: int = 6,
                   exclude: Path | str | None = None) -> list[str]:
    """Copy the entries of the newest `runs` earlier run folders of `slug` (same registry key id only) into this run's
    "earlier" list, once per run (a resume keeps the first import). `exclude`: a folder whose history files are never
    read (the current run; in a paired run the paired run folder, so a track never reads its sibling tracks). Returns
    the history files read. Never raises."""
    try:
        path = path_of(run_dir)
        data = load(run_dir)
        if data.get("earlier_from") is not None or runs <= 0:
            return list(data.get("earlier_from") or [])
        root = (Path(runs_dir) / slug).resolve()
        mine = Path(run_dir).resolve()
        skip = Path(exclude).resolve() if exclude else mine
        found = []
        for candidate in [*root.glob(f"*/{FILE}"), *root.glob(f"*/*/{FILE}")]:
            folder = candidate.resolve().parent
            if folder == mine or folder == skip or skip in folder.parents:
                continue
            found.append(candidate.resolve())
        found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        # the run folder of a history file: <slug>/<run>/ itself, or <slug>/<run>/ above a paired run's <track>/
        run_of = {p: (p.parent if p.parent.parent == root else p.parent.parent) for p in found}
        newest = list(dict.fromkeys(run_of[p] for p in found))[:runs]
        read = [p for p in found if run_of[p] in newest]
        rows: list[dict] = []
        for candidate in read:
            for entry in _read(candidate).get("entries") or []:
                if isinstance(entry, dict) and (key_id is None or entry.get("key_id") in (None, key_id)):
                    rows.append(entry)
        rows.sort(key=lambda e: float(e.get("time") or 0.0))
        data["earlier"] = rows[-MAX_EARLIER:]
        data["earlier_from"] = [str(p) for p in read]
        if key_id and not data.get("key_id"):
            data["key_id"] = key_id
        _write(path, data)
        return list(data["earlier_from"])
    except Exception:  # noqa: BLE001
        return []


# ------------------------------------------------------------------------------------------ analysis


def identity(failure: dict) -> str:
    """A failing case's identity across names and runs: its input's SHA-256 prefix, else its name."""
    return str(failure.get("input") or f"name:{failure.get('case')}")


def defeats(items: list[dict], *, blocking_only: bool = True) -> dict[str, dict]:
    """Per failing case identity: {"cases": names seen, "hashes": distinct solver SHA-256s that failed it, "methods",
    "classes": Counter, "message": the newest checker line, "bytes", "limit", "runs"}. `blocking_only`: count only
    failures on known-feasible blocking cases (a failure there scores 0 on a feasible instance)."""
    out: dict[str, dict] = {}
    for entry in items:
        for failure in entry.get("failures") or []:
            if blocking_only and not failure.get("blocking"):
                continue
            row = out.setdefault(identity(failure), {"cases": [], "hashes": set(), "methods": [], "classes": Counter(),
                                                     "message": "", "bytes": None, "limit": None, "runs": set(),
                                                     "kind": failure.get("kind")})
            if failure.get("case") and failure["case"] not in row["cases"]:
                row["cases"].append(failure["case"])
            if entry.get("sha256"):
                row["hashes"].add(entry["sha256"])
            method = entry.get("method")
            if method and method not in row["methods"]:
                row["methods"].append(method)
            row["classes"][str(failure.get("class") or "failed")] += 1
            row["message"] = failure.get("message") or row["message"]
            row["bytes"] = failure.get("bytes") or row["bytes"]
            row["limit"] = failure.get("limit") or row["limit"]
            if entry.get("run"):
                row["runs"].add(entry["run"])
    return out


def _kb(n) -> str:
    if not isinstance(n, (int, float)):
        return "size unknown"
    return f"{n / 1024:.0f} KB" if n < 10 * 2**20 else f"{n / 2**20:.1f} MB"


def _clip(text: str, n: int) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[: max(0, n - 3)] + "..."


def summary(items: list[dict], *, consumer: str = "a2", chars: int = CHARS, run: str | None = None) -> str:
    """The bounded prompt text of a failure history (oldest first in `items`): the cases that keep failing (with how
    many distinct solvers and which methods they defeated and the checker's message), then the newest attempts
    (method, how made, what failed, what was tried, the review's diagnosis). "" when nothing failed. `run`: the
    current run key (attempts of other runs are labelled as earlier runs)."""
    failing = [e for e in items if e.get("failures")]
    if not failing:
        return ""
    hard = defeats(failing)
    hard = dict(sorted(hard.items(), key=lambda kv: (-len(kv[1]["hashes"]), kv[1]["cases"][:1])))
    own = sum(1 for e in failing if run is None or e.get("run") == run)
    lines = [f"{len(failing)} earlier attempt(s) failed on visible cases"
             + (f" ({own} in this run, {len(failing) - own} in earlier runs)" if run is not None else "") + "."]
    if hard:
        lines.append("Known-feasible blocking cases that keep failing (a feasible solution is known for each, so an "
                     "empty, infeasible, late or missing answer scores 0):")
        for _ident, row in list(hard.items())[:CASES_SHOWN]:
            classes = ", ".join(f"{k} x{v}" for k, v in row["classes"].most_common(3))
            methods = "; ".join(_clip(m, 60) for m in row["methods"][:4])
            lines.append(f"- {row['cases'][0]} ({row.get('kind') or 'case'}, {_kb(row['bytes'])}"
                         + (f", limit {row['limit']} s" if row.get("limit") else "")
                         + f"): failed by {len(row['hashes'])} distinct solver(s) [{classes}]"
                         + (f" under method(s) {methods}" if methods else "")
                         + (f"; checker: \"{_clip(row['message'], 160)}\"" if row.get("message") else ""))
    lines.append("Attempts, newest first:")
    for entry in list(reversed(failing))[:ATTEMPTS_SHOWN]:
        where = "" if run is None or entry.get("run") == run else (
            " [registry record]" if entry.get("how") == "registry record" else f" [earlier run {entry.get('run')}]")
        made = entry.get("how") or "candidate"
        parent = f" of {entry['parent']}" if entry.get("parent") and made in ("repair", "feasibility repair", "revision") else ""
        failed = ", ".join(f"{f.get('case')} [{f.get('class')}]" for f in (entry.get("failures") or [])[:5])
        more = len(entry.get("failures") or []) - 5
        text = (f"- {entry.get('label') or entry.get('stage')} {entry.get('candidate')}{where}: "
                f"{_clip(entry.get('method') or 'method unknown', 70)}, {made}{parent}"
                + (f", formulation v{entry['formulation']}" if entry.get("formulation") else "")
                + f"; {entry.get('passed', '?')}/{entry.get('cases', '?')} passed; failed {failed}"
                + (f" and {more} more" if more > 0 else ""))
        if entry.get("tried"):
            text += f"; tried: {_clip(entry['tried'], 220)}"
        elif entry.get("how") == "registry record":  # no notes of its own: its recorded checker line
            said = next((f.get("message") for f in entry.get("failures") or [] if f.get("message")), "")
            if said:
                text += f"; checker: \"{_clip(said, 160)}\""
        diagnosis = [d for d in entry.get("diagnosis") or [] if d][:1]
        if diagnosis:
            text += f"; diagnosis: {_clip(diagnosis[0], 220)}"
        lines.append(text)
    if consumer == "a1":
        lines.append("Check the formulation's feasibility strategy against each violated requirement. Identify "
                     "a structural assumption that failed, derive a different mechanism, and predict when it fails.")
    else:
        lines.append("Do not repeat what failed. Use these counterexamples to diagnose the violated invariant. "
                     "Repair it for arbitrary inputs and retain time for objective improvement.")
    text = "\n".join(lines)
    if len(text) > chars:
        text = text[: chars - 40].rsplit("\n", 1)[0] + "\n(history truncated)"
    return text


def patterns(run_dir: Path | str) -> str:
    """Fresh designs see failure classes and method coverage, without input fingerprints or answers."""
    groups = defaultdict(set)
    symptoms = Counter()
    for item in entries(run_dir, earlier=False):
        for failure in item.get("failures") or []:
            key = (item.get("method") or "unknown", failure.get("class") or "failed")
            groups[key].add(identity(failure))
            # Retain the constraint description, dropping identifiers, quantities and decision vectors.
            message = str(failure.get("message") or "").replace(str(failure.get("case") or ""), "")
            message = re.split(r"[\[\{\n]", message)[0]
            symptom = re.sub(r"\S*\d\S*", "…", message).strip(" :,")[:120]
            if symptom:
                symptoms[symptom] += 1
    if not groups:
        return ""
    lines = [f"- {method} / {kind} on {len(inputs)} distinct inputs"
             for (method, kind), inputs in list(groups.items())[-12:]]
    lines += [f"- Checker symptom: {message}" for message, _ in symptoms.most_common(4)]
    return "## Failure patterns in this run. Reconsider the underlying algorithm.\n" + "\n".join(lines)


def section(run_dir: Path | str, consumer: str = "a2", *, chars: int = CHARS) -> str:
    """The prompt section for `consumer` ("a1" | "a2") from the run's history file; "" when nothing failed yet. Never
    raises (the history is an aid). A5 never gets it: the checker stays independent of the authors' history."""
    if consumer not in ("a1", "a2"):
        return ""
    try:
        data = load(run_dir)
        items = [e for e in [*data["registry"], *data["earlier"], *data["entries"]] if isinstance(e, dict)]
        own_run = next((e.get("run") for e in reversed(data["entries"]) if isinstance(e, dict) and e.get("run")), None)
        body = summary(items, consumer=consumer, chars=chars - 80, run=own_run)
    except Exception:  # noqa: BLE001
        return ""
    if not body:
        return ""
    return "## Failure history of this problem (earlier attempts; learn from them)\n" + body


def hashes_by_case(items: list[dict]) -> dict[str, set[str]]:
    """identity -> distinct solver hashes with a recorded blocking failure (defeats(), hashes only)."""
    out: dict[str, set[str]] = defaultdict(set)
    for ident, row in defeats(items).items():
        out[ident] |= set(row["hashes"])
    return dict(out)
