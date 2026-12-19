"""Research memory (architecture section 8). Owner: INFRA agent.

Append-only JSONL stores under <state>/memory/<kind>.jsonl, shared across problems and processes
(file locks). A5's unseen tests and private notes live in a separate store (<state>/memory_private/),
returned only when private=True.

Kinds: literature (sources, variant assumptions, evidence quality), algorithms (successful components,
dependencies, resource profiles, instance types), mathematics (formulations, proofs, mappings,
assumptions; conjectures flagged), failures (reduced counterexamples, failed methods, root causes,
regression tests), experiments (parents, prompts, settings, seeds, results, promotion reasons).

A record is any JSON object; add() stamps it with "id", "time" and "problem" (and "private": true in the
private store). Mark unverified results with "conjecture": true (or "status": "conjecture"/"hypothesis"/
"open"); digest() labels them. Standard library only.
"""

from __future__ import annotations

import fcntl
import json
import re
import threading
import time
import uuid
from pathlib import Path

KINDS = ("literature", "algorithms", "mathematics", "failures", "experiments")

_META = ("id", "time", "problem", "private")
_FIRST = ("title", "name", "summary", "method", "family", "claim", "statement", "result", "status")
_STOP = frozenset("the and for with from that this are was were into onto over under per via its use used using "
                  "can not but all any each when then than also such has have had our their they them".split())
_CONJECTURE = ("conjecture", "hypothesis", "open", "unverified")


class Memory:
    def __init__(self, root: Path):
        """`root` is the state folder: shared records go to root/memory/, A5's to root/memory_private/."""
        self.root = Path(root)
        self._lock = threading.Lock()  # flock is per open file; this also orders threads of one process

    def path(self, kind: str, private: bool = False) -> Path:
        if kind not in KINDS:
            raise ValueError(f"unknown memory kind {kind!r}; use one of {KINDS}")
        return self.root / ("memory_private" if private else "memory") / f"{kind}.jsonl"

    def add(self, kind: str, record: dict, *, problem: str | None = None, private: bool = False) -> str:
        """Store a record (adds id, time, problem). Returns its id."""
        if not isinstance(record, dict):
            raise TypeError("a memory record is a dict")
        row = dict(record)
        row["id"] = uuid.uuid4().hex[:12]
        row["time"] = time.time()
        row["problem"] = problem if problem is not None else record.get("problem")
        if private:
            row["private"] = True
        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
        path = self.path(kind, private)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, path.open("a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(line)  # one write of one line: readers never see half a record
            f.flush()
        return row["id"]

    def query(self, kind: str, *, text: str | None = None, problem: str | None = None,
              exclude_problem: str | None = None, limit: int = 10, private: bool = False) -> list[dict]:
        """Most relevant records: keyword overlap with `text`, newest first on ties."""
        return [row for _, row in self._ranked(kind, text, problem, exclude_problem, private)[:max(0, limit)]]

    def digest(self, text: str, *, exclude_problem: str | None = None, limit: int = 8) -> str:
        """A short prompt-ready summary of relevant non-private records across kinds (for A1 at the start
        of a new problem). Conjectures are labelled as such. Empty when nothing is relevant."""
        scored = [(score, row.get("time", 0), kind, row) for kind in KINDS
                  for score, row in self._ranked(kind, text, None, exclude_problem, False)[:limit]]
        if not scored:
            return ""
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
        lines = ["Research memory from earlier problems (check that each record's assumptions hold for this "
                 "problem before reusing it):"]
        for _, _, kind, row in scored[:limit]:
            label = " CONJECTURE (unverified)" if _is_conjecture(row) else ""
            origin = f" from {row['problem']}" if row.get("problem") else ""
            lines.append(f"- [{kind}{origin}]{label} {_summary(row)}")
        return "\n".join(lines)

    # ----------------------------------------------------------------------------------------- reading

    def _read(self, kind: str, private: bool) -> list[dict]:
        path = self.path(kind, private)
        if not path.is_file():
            return []
        with self._lock, path.open("r", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            text = f.read()
        rows = []
        for line in text.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue  # a torn line from a crashed writer: skip it
            if isinstance(row, dict):
                rows.append(row)
        return rows

    def _ranked(self, kind: str, text: str | None, problem: str | None, exclude_problem: str | None,
                private: bool) -> list[tuple[int, dict]]:
        rows = self._read(kind, False) + (self._read(kind, True) if private else [])
        if problem is not None:
            rows = [r for r in rows if r.get("problem") == problem]
        if exclude_problem is not None:
            rows = [r for r in rows if r.get("problem") != exclude_problem]
        words = _words(text) if text else set()
        scored = [(len(words & _words(_flatten(r))) if words else 0, r) for r in rows]
        if words:
            scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: (s[0], s[1].get("time", 0)), reverse=True)
        return scored


def _words(text: str) -> set[str]:
    """Lower-case keywords of at least 3 characters, minus stop words, with a plural -s removed."""
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if len(w) < 3 or w in _STOP:
            continue
        out.add(w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _flatten(value) -> str:
    if isinstance(value, dict):
        return " ".join(f"{k} {_flatten(v)}" for k, v in value.items() if k not in ("id", "time"))
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten(v) for v in value)
    return str(value)


def _is_conjecture(row: dict) -> bool:
    return bool(row.get("conjecture")) or str(row.get("status", "")).lower() in _CONJECTURE


def _summary(row: dict, width: int = 400) -> str:
    keys = [k for k in _FIRST if k in row] + [k for k in row if k not in _FIRST and k not in _META
                                               and k != "conjecture"]
    parts = []
    for k in keys:
        v = row[k]
        text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
        parts.append(f"{k}: {' '.join(text.split())}")
    out = "; ".join(parts)
    return out if len(out) <= width else out[: width - 3] + "..."
