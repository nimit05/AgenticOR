"""The combined mode's task queue, A2 call pools and casting (docs/COMBINED.md, "Tasks, pools and casting").

    Queue     what the team works on: one journal (<team>/tasks.jsonl) of declared tasks and what became of them
    Pools     A2's development calls by purpose: one ledger (<team>/pools.jsonl), feasibility first
    Cast      who writes the next task and with which models: writers alternate, the opposite side reviews, a side whose
              provider is out hands its eligible writing over and its reviews wait, bounded, and come first afterwards
    stall     when a repeated confirmed failure must change the writer or the strategy
    accounting, answers     what the call records say: totals per role and side, and the calls of one job by exact id

Both journals are append-only: every operation is one transaction under the file's lock that reads the journal, decides
and appends fsynced rows, so threads, processes and a resume all decide from the same record. A journal that cannot be
read completely is refused (Damaged): read as empty it would run work twice and spend calls twice.

The rules are pure functions (pool_order, may_start, stall). Nothing here runs unless the coordinator of a combined run
creates it.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from fora import combined, config, llm
from fora.types import (CRASH, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, TIMEOUT, TOO_LARGE, Budget, BudgetExceeded,
                        Context)

TASKS = "tasks.jsonl"
POOLS = "pools.jsonl"  # not calls*.jsonl: every reader of the model-call records globs that name
REVIEW = "review"  # the kind of a task done by its reviewer side; every other kind is done by its writer side
OPEN, RUNNING, DONE, FAILED, STALE, REPLACED = "open", "running", "done", "failed", "stale", "replaced"
REFUNDS = 8  # unanswered calls given back per role and run: beyond it an outage spends the budget like any other call
OUTAGE_S = 300.0  # a side whose provider answered nothing gets no work for this long, then one call tries it again
_PROCESS = uuid.uuid4().hex[:12]


class Damaged(RuntimeError):
    """A journal that cannot be read completely: the run holds until it is repaired."""


class Stale(RuntimeError):
    """The result was made against another parent, required list or attempt: rebase, review and test it again."""


class NoWriter(RuntimeError):
    """Both sides' providers are out; `until` is when the first may be tried again."""

    def __init__(self, until: float):
        super().__init__(f"no model side is available before {time.strftime('%H:%M:%S', time.localtime(until))}")
        self.until = until


# ------------------------------------------------------------------------------------------------ journal


class Journal:
    """An append-only JSONL file with numbered rows. One transaction at a time over threads and processes: each opens
    the file itself, and flock is per open file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._seen = 0  # rows this object has seen: a journal that shrank was damaged

    @contextmanager
    def transaction(self) -> Iterator[tuple[list[dict], Callable[[dict], dict]]]:
        """(the rows so far, append(row)): what was read stays true until the transaction ends."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)  # released when the file closes
            rows = self._read(handle)

            def append(row: dict) -> dict:
                row = {"seq": len(rows) + 1, "time": round(time.time(), 3)} | row
                size = os.fstat(handle.fileno()).st_size
                try:
                    handle.write(json.dumps(row, sort_keys=True).encode() + b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                except OSError:  # a full disk: never leave half a row for the next reader
                    os.ftruncate(handle.fileno(), size)
                    raise
                rows.append(row)
                self._seen = len(rows)
                return row

            yield rows, append

    def rows(self) -> list[dict]:
        with self.transaction() as (rows, _append):
            return rows

    def _read(self, handle) -> list[dict]:
        handle.seek(0)
        data = handle.read()
        if data and not data.endswith(b"\n"):
            raise Damaged(f"{self.path}: the last row is incomplete")
        rows = []
        for number, line in enumerate(data.splitlines(), 1):
            try:
                row = json.loads(line)
            except ValueError as error:
                raise Damaged(f"{self.path}: row {number} is not JSON") from error
            if not isinstance(row, dict) or row.get("seq") != number or not isinstance(row.get("event"), str):
                raise Damaged(f"{self.path}: row {number} is out of sequence")
            rows.append(row)
        if len(rows) < self._seen:
            raise Damaged(f"{self.path}: {len(rows)} rows where {self._seen} were recorded")
        self._seen = len(rows)
        return rows


# -------------------------------------------------------------------------------------------------- queue


@dataclass(frozen=True)
class Task:
    """One declared job. `writer` owns the change until the task closes and `reviewer` is always the opposite side; a
    REVIEW task keeps the change's writer and is done by its reviewer."""

    id: str
    problem: str
    kind: str  # REVIEW, or what is written: "build", "repair", "search", "integrate", ...
    role: str  # the model role that does it ("a2")
    strategy: str
    writer: str
    reviewer: str
    parents: tuple[str, ...]  # SHA-256 of the composed parents (none: a root)
    required_version: int  # of the required case list the work was given
    inputs: tuple[str, ...]  # names of what the job may see
    expected: str  # what a finished task delivers
    deadline: float | None = None  # epoch seconds; an unstarted task past it is closed
    pool: str | None = None  # the A2 pool its calls are for (A2_PURPOSES)
    avoid: tuple[str, ...] = ()  # sides that stalled on this work: it is never handed over to them
    replaces: str | None = None  # the stale or handed-over task this one was issued for

    @property
    def side(self) -> str:
        """The side that does the task."""
        return self.reviewer if self.kind == REVIEW else self.writer


@dataclass
class Entry:
    """A task with its state, folded from the journal."""

    task: Task
    status: str = OPEN
    owner: str | None = None  # the process that runs it
    reopened: int = 0  # times a killed process left it running
    result: Any = None  # of a finished task, or the result a stale commit offered (the draft to rebase)
    why: str | None = None
    cause: str | None = None  # of a failed task
    replaced_by: str | None = None


@dataclass
class Board:
    """The journal's state at one moment: what may_start and Cast decide from."""

    entries: dict[str, Entry]
    out: dict[str, float]  # side -> when its provider may be tried again

    def available(self, side: str, now: float | None = None) -> bool:
        return self.out.get(side, 0.0) <= (time.time() if now is None else now)

    def awaiting(self, now: float | None = None) -> list[Task]:
        """The reviews that wait for a side whose provider is out."""
        return [e.task for e in self.entries.values() if e.task.kind == REVIEW and e.status in (OPEN, RUNNING)
                and not self.available(e.task.reviewer, now)]


def _task(data: dict) -> Task:
    return Task(**data | {k: tuple(data.get(k) or ()) for k in ("parents", "inputs", "avoid")})


def _board(rows: Iterable[dict], path: Path) -> Board:
    board = Board({}, {})
    try:
        for row in rows:
            event = row["event"]
            if event == "outage":
                board.out[row["side"]] = float(row["until"])
                continue
            if event == "answered":
                board.out.pop(row["side"], None)
                continue
            if event == "add":
                task = _task(row["task"])
                board.entries[task.id] = Entry(task)
                if task.replaces:
                    old = board.entries[task.replaces]
                    old.replaced_by = task.id
                    old.status = STALE if old.status == STALE else REPLACED
                continue
            entry = board.entries[row["id"]]
            entry.why = row.get("why")
            if event == "start":
                entry.status, entry.owner = RUNNING, row["owner"]
            elif event == "commit":
                entry.status, entry.result = DONE, row["result"]
            elif event == "stale":
                entry.status, entry.result = STALE, row["result"]
            elif event == "fail":
                entry.status, entry.cause = FAILED, row["cause"]
            elif event == "release":
                entry.status, entry.owner = OPEN, None
            elif event == "reopen":
                entry.status, entry.owner, entry.reopened = OPEN, None, entry.reopened + 1
            else:
                raise KeyError(event)
    except (KeyError, TypeError, ValueError) as error:
        raise Damaged(f"{path}: row {row.get('seq')} does not follow from the rows before it ({error!r})") from error
    return board


def _owner() -> str:
    return f"{os.getpid()}-{_PROCESS}"


class Queue:
    """The team's tasks. Every method is atomic over threads and processes."""

    def __init__(self, team_dir: Path):
        self.journal = Journal(Path(team_dir) / TASKS)

    @contextmanager
    def _open(self) -> Iterator[tuple[Board, Callable[[dict], dict]]]:
        with self.journal.transaction() as (rows, append):
            yield _board(rows, self.journal.path), append

    def board(self) -> Board:
        with self._open() as (board, _append):
            return board

    def open(self) -> list[Task]:
        return [e.task for e in self.board().entries.values() if e.status == OPEN]

    def recover(self) -> list[Task]:
        """At a phase's start: re-open the tasks an earlier process left running (it was killed) and return them. A
        task is re-opened once; killed a second time it fails as "interrupted", so it cannot take every phase down.
        The earlier process, should it still live, can no longer commit them (_mine)."""
        found = []
        with self._open() as (board, append):
            for entry in board.entries.values():
                if entry.status != RUNNING or entry.owner == _owner():
                    continue
                if entry.reopened:
                    append({"event": "fail", "id": entry.task.id, "cause": "interrupted",
                            "why": "its process was killed again after the task was re-opened"})
                else:
                    append({"event": "reopen", "id": entry.task.id, "why": f"process {entry.owner} left it running"})
                    found.append(entry.task)
        return found

    def add(self, *, problem: str, kind: str, role: str, strategy: str, writer: str, required_version: int,
            expected: str, parents: Iterable[str] = (), inputs: Iterable[str] = (), deadline: float | None = None,
            pool: str | None = None, avoid: Iterable[str] = ()) -> Task:
        """Declare a task; its reviewer is the side opposite `writer`."""
        with self._open() as (board, append):
            return self._add(board, append, dict(
                problem=problem, kind=kind, role=role, strategy=strategy, writer=writer, parents=parents,
                required_version=required_version, inputs=inputs, expected=expected, deadline=deadline, pool=pool,
                avoid=avoid))

    @staticmethod
    def _add(board: Board, append, data: dict) -> Task:
        if data.get("pool") is not None and data["pool"] not in A2_PURPOSES:
            raise ValueError(f"unknown pool {data['pool']!r}: one of {A2_PURPOSES}")
        task = _task(data | {"id": f"t{len(board.entries) + 1:04d}", "reviewer": combined.opposite(data["writer"])})
        append({"event": "add", "task": asdict(task)})
        return task

    def take(self, ready: Callable[[Task, Board], bool] = lambda task, board: True) -> Task | None:
        """Start the next task that is `ready` (Cast.ready): reviews first, then in the order declared. None when there
        is none. Tasks past their deadline are closed on the way."""
        now = time.time()
        with self._open() as (board, append):
            waiting = [e.task for e in board.entries.values() if e.status == OPEN]
            for task in sorted(waiting, key=lambda t: t.kind != REVIEW):  # a stable sort keeps the declared order
                if task.deadline is not None and now >= task.deadline:
                    append({"event": "fail", "id": task.id, "cause": "deadline", "why": "it passed unstarted"})
                elif ready(task, board):
                    append({"event": "start", "id": task.id, "owner": _owner()})
                    return task
        return None

    def commit(self, task: Task, *, result: dict, parents: Iterable[str], required_version: int) -> None:
        """Accept a result made from the task's declared parents and required list. `parents` and `required_version` are
        the ones in force now. Any difference is recorded with the offered result and raised as Stale: reissue() it."""
        moved = []
        if sorted(parents) != sorted(task.parents):
            moved.append(f"its parents were {[p[:12] for p in task.parents]} and are now {[p[:12] for p in parents]}")
        if required_version != task.required_version:
            moved.append(f"the required list moved from version {task.required_version} to {required_version}")
        with self._open() as (board, append):
            self._mine(board, task)
            if not moved:
                append({"event": "commit", "id": task.id, "result": result})
                return
            why = "; ".join(moved)
            append({"event": "stale", "id": task.id, "result": result, "why": why})
        raise Stale(f"{task.id}: {why}")

    def fail(self, task: Task, why: str, cause: str) -> None:
        """Close a task without a result. `cause` is the failure's class ("infeasible", "checker_error", ...)."""
        with self._open() as (board, append):
            self._mine(board, task)
            append({"event": "fail", "id": task.id, "why": why, "cause": cause})

    def release(self, task: Task, why: str) -> None:
        """Return a started task unfinished (its provider is out): it waits for its side, or is handed over."""
        with self._open() as (board, append):
            self._mine(board, task)
            append({"event": "release", "id": task.id, "why": why})

    def reissue(self, task: Task, why: str, **changes) -> Task:
        """A new task for the same work with `changes` (new parents after a Stale, another writer), naming the task it
        replaces. The old one keeps its record and can be neither started nor committed any more."""
        with self._open() as (board, append):
            return self._reissue(board, append, task, why, changes)

    def _reissue(self, board: Board, append, task: Task, why: str, changes: dict) -> Task:
        entry = board.entries[task.id]
        if entry.replaced_by or entry.status == DONE:
            raise ValueError(f"{task.id} is {entry.status}, replaced by {entry.replaced_by}")
        if entry.status == RUNNING:
            self._mine(board, task)
        data = {f.name: getattr(task, f.name) for f in fields(Task)} | changes | {"replaces": task.id}
        return self._add(board, _with(append, why=why), data)

    @staticmethod
    def _mine(board: Board, task: Task) -> None:
        """The task still runs in this process: an attempt that was re-opened elsewhere can write nothing."""
        entry = board.entries[task.id]
        if entry.status != RUNNING or entry.owner != _owner():
            raise Stale(f"{task.id} is {entry.status}" + (f" in process {entry.owner}" if entry.owner else "")
                        + ": this attempt no longer owns it")


def _with(append, **extra):
    return lambda row: append(row | extra)


# -------------------------------------------------------------------------------------------------- pools

A2_PURPOSES = ("build", "alternative", "integrate")  # construction and repair; another method; integration


def pool_order(purpose: str, feasible: bool) -> tuple[str, ...]:
    """The pools a call for `purpose` may use, in order. Feasibility first: while there is no verified feasible
    baseline, construction and repair may use every pool and optional work only its own. With one, unused build calls
    serve optional work, and the flexible calls go last: a later blocker may still need them for a repair."""
    if purpose not in A2_PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}: one of {A2_PURPOSES}")
    if purpose == "build":
        return ("build", "flexible") if feasible else ("build", "flexible", "alternative", "integrate")
    return (purpose, "build", "flexible") if feasible else (purpose,)


def ceilings(settings) -> dict[str, int]:
    """The team's model calls per role for budget.json: the two tracks' together ([budget] calls times [paired]
    calls_per_track, twice); A2's are the pools'. `settings` are the launch's: a worker's already hold these."""
    share = float(settings.paired.get("calls_per_track", 1.0))
    calls = {role: 2 * int(round(share * int(n))) for role, n in settings.budget["calls"].items()}
    return calls | {"a2": combined.policy(settings).a2_calls}


@dataclass
class _Ledger:
    """The pools' state, folded from their ledger."""

    charged: dict[str, int]
    purposes: dict[str, int]
    calls: dict[str, str]  # call id -> the pool it charged
    feasible: bool = False
    refunded: dict[str, int] = field(default_factory=dict)
    refused: dict[str, int] = field(default_factory=dict)
    settled: set[str] = field(default_factory=set)  # call ids whose refund was decided


class Pools:
    """A2's development calls. The ledger is the only authority: a charge is on disk before the request is sent, so a
    kill never gives one back, and no phase, thread or restart can go above a pool."""

    def __init__(self, team_dir: Path, policy: combined.Policy):
        self.journal = Journal(Path(team_dir) / POOLS)
        self.limits = dict(policy.a2_pools)

    @contextmanager
    def _open(self) -> Iterator[tuple[_Ledger, Callable[[dict], dict]]]:
        with self.journal.transaction() as (rows, append):
            if not rows:
                append({"event": "open", "pools": self.limits})
            yield self._fold(rows), append

    def _fold(self, rows: list[dict]) -> _Ledger:
        if rows[0].get("pools") != self.limits:
            raise Damaged(f"{self.journal.path}: it was opened for {rows[0].get('pools')}, not {self.limits}")
        state = _Ledger(dict.fromkeys(self.limits, 0), dict.fromkeys(A2_PURPOSES, 0), {})
        try:
            for row in rows[1:]:
                if row["event"] == "charge":
                    state.charged[row["pool"]] += 1
                    state.purposes[row["purpose"]] += 1
                    state.calls[row["call"]] = row["pool"]
                elif row["event"] == "refund":
                    state.settled.add(row["call"])
                    counts = state.refunded if row["granted"] else state.refused
                    counts[row["role"]] = counts.get(row["role"], 0) + 1
                    if row["granted"] and row["pool"]:
                        state.charged[row["pool"]] -= 1
                elif row["event"] == "baseline":
                    state.feasible = bool(row["feasible"])
                else:
                    raise KeyError(row["event"])
        except (KeyError, TypeError) as error:
            raise Damaged(f"{self.journal.path}: row {row.get('seq')} is not a pool entry ({error!r})") from error
        return state

    def baseline(self, feasible: bool, why: str) -> None:
        """Whether a verified feasible baseline exists: set when one is frozen, cleared when a blocker defeats it."""
        with self._open() as (state, append):
            if state.feasible != feasible:
                append({"event": "baseline", "feasible": feasible, "why": why})

    def charge(self, purpose: str, *, call: str | None = None, **who) -> str:
        """Take one call for `purpose` and return the pool it came from; BudgetExceeded when none is left for it.
        `call`: the model call's id, which a refund names; `who`: the task and side, recorded."""
        with self._open() as (state, append):
            for pool in pool_order(purpose, state.feasible):
                if state.charged[pool] < self.limits[pool]:
                    append(who | {"event": "charge", "pool": pool, "purpose": purpose,
                                  "call": call or uuid.uuid4().hex})
                    return pool
        raise BudgetExceeded(f"a2: no call left for {purpose} ({'with' if state.feasible else 'without'} a feasible "
                             "baseline)")

    def refund(self, role: str, call: str, why: str) -> bool:
        """Record a call of any role that the provider never answered, and whether it is given back: at most REFUNDS per
        role and run, each call once."""
        role = role.split(":")[0]
        with self._open() as (state, append):
            if call in state.settled:
                return False
            granted = state.refunded.get(role, 0) < REFUNDS
            append({"event": "refund", "role": role, "call": call, "pool": state.calls.get(call), "granted": granted,
                    "why": why[:300]})
            return granted

    def left(self, purpose: str) -> int:
        """The calls `purpose` could still get, borrowed ones included."""
        with self._open() as (state, _append):
            return sum(self.limits[p] - state.charged[p] for p in pool_order(purpose, state.feasible))

    def summary(self) -> dict:
        with self._open() as (state, _append):
            return {"feasible_baseline": state.feasible, "limits": self.limits, "charged": state.charged,
                    "purposes": state.purposes, "refunded": state.refunded, "refund_refused": state.refused}


# ------------------------------------------------------------------------------------------------ casting


def may_start(task: Task, board: Board, pending: int, now: float | None = None) -> bool:
    """The outage rule. A task needs its own side. While the reviewer's provider is out, writing goes on only as long as
    the drafts that wait for that review, or will, number fewer than `pending`."""
    if not board.available(task.side, now):
        return False
    if task.kind == REVIEW or board.available(task.reviewer, now):
        return True
    writing = sum(e.status == RUNNING and e.task.kind != REVIEW and not board.available(e.task.reviewer, now)
                  for e in board.entries.values())
    return len(board.awaiting(now)) + writing < pending


class Cast:
    """Who does what. It holds the team's queue and pools; its own state (outages) is in the queue's journal."""

    def __init__(self, settings, team_dir: Path):
        self.settings = settings
        self.team_dir = Path(team_dir)
        self.policy = combined.policy(settings)
        self.queue = Queue(team_dir)
        self.pools = Pools(team_dir, self.policy)

    def resume(self, budget: Budget) -> list[Task]:
        """Once at a phase's start, before any job: the re-opened tasks. `budget` counts at least the calls on record
        (state.json is saved less often): the team's own and its two A5 sessions', A2's as charged before they were
        sent, less the refunds; and what A3 used above its limit was moved from A4's (_Run.searches). A journal that
        lost what the call record names (it was emptied or removed between phases) is Damaged."""
        with self.pools._open() as (ledger, _append):
            known, refunded = set(ledger.calls), ledger.refunded
        entries = self.queue.board().entries
        for row in _rows(self.team_dir / "calls.jsonl")[0]:
            if row.get("task") and row["task"] not in entries:
                raise Damaged(f"{self.queue.journal.path}: {row['task']} made calls and is not in it")
            if row.get("pool") and row.get("call") not in known:
                raise Damaged(f"{self.pools.journal.path}: call {row.get('call')} was made and is not in it")
        made = calls_made(self.team_dir, *(self.team_dir.parent / name for name in combined.VERIFIERS.values()))
        made["a2"] = made.get("a2", set()) | known
        for role, ids in made.items():
            budget.used[role] = max(budget.used.get(role, 0), len(ids) - refunded.get(role, 0))
        moved = budget.used.get("a3", 0) - budget.calls.get("a3", float("inf"))
        if moved > 0 and "a4" in budget.calls:
            budget.calls |= {"a3": budget.used["a3"], "a4": max(0, budget.calls["a4"] - moved)}
        return self.queue.recover()

    # Sides

    def available(self, side: str) -> bool:
        return self.queue.board().available(side)

    def writer(self, role: str, *, avoid: Iterable[str] = (), prefer: str | None = None) -> str:
        """The side to write `role`'s next task: an available one, not in `avoid` (a stall's switch) when there is a
        choice, `prefer` if given, else the one that did not write the role's last task. The roles start on alternating
        sides, so A3 and A4 start apart. NoWriter when both providers are out. When the answer is in `avoid`, only that
        side is available: change the strategy instead."""
        board = self.queue.board()
        sides = [s for s in config.SIDES if board.available(s)]
        if not sides:
            raise NoWriter(min(board.out.values()))
        last = [e.task.writer for e in board.entries.values() if e.task.role == role and e.task.kind != REVIEW]
        turn = combined.opposite(last[-1]) if last else config.SIDES[config.AUTHOR_ROLES.index(role) % 2]
        return min(sides, key=lambda s: (s in set(avoid), s != prefer, s != turn))

    def ready(self, task: Task, board: Board) -> bool:
        """For Queue.take: may_start under this run's policy."""
        return may_start(task, board, self.policy.pending_reviews)

    def outage(self, side: str, until: float, why: str = "") -> None:
        """`side`'s provider answers nothing: no work for it before `until`."""
        combined.opposite(side)  # refuses an unknown side
        with self.queue._open() as (board, append):
            if until > board.out.get(side, 0.0):
                append({"event": "outage", "side": side, "until": until, "why": why[:300]})

    def answered(self, side: str) -> None:
        """`side`'s provider answered: an outage recorded for it is over."""
        with self.queue._open() as (board, append):
            if side in board.out:
                append({"event": "answered", "side": side})

    @property
    def pending(self) -> list[Task]:
        """The drafts awaiting a side whose provider is out. Queue.take serves them first when it is back."""
        return self.queue.board().awaiting()

    def hand_over(self) -> list[Task]:
        """Give the open writing of a side whose provider is out to the available side, and return the new tasks. A
        review never moves (its reviewer would be the writer), nor does A5's work (its session belongs to one side) or
        work the other side stalled on."""
        moved = []
        with self.queue._open() as (board, append):
            for entry in list(board.entries.values()):
                task = entry.task
                if entry.status != OPEN or task.kind == REVIEW or task.role not in config.AUTHOR_ROLES:
                    continue
                if board.available(task.writer) or not board.available(task.reviewer) or task.reviewer in task.avoid:
                    continue
                new = self.queue._reissue(board, append, task, f"{task.writer}'s provider is out",
                                          {"writer": task.reviewer})
                board.entries[new.id] = Entry(new)
                moved.append(new)
        return moved

    # Contexts

    def models(self, side: str) -> dict[str, list[str]]:
        """Role -> model list of a job written by `side`: the paired run's rule for the track that side authors (one
        pinned model per list, "a5" the opposite one, "audit" opposite the A5 it audits)."""
        track = next(name for name, s in config.paired_sides(self.settings.paired).items() if s == side)
        return config.paired_models(self.settings.paired, track)

    def context(self, ctx: Context, side: str, *, pool: str | None = None, task: Task | None = None) -> JobContext:
        """The Context of one job written by `side`. It shares `ctx`'s folder, call record, counters and log; its model
        routing, its deadline (never after the task's) and its list of answered calls are its own, so jobs of different
        sides run in parallel threads. `pool` (default: the task's): what its A2 calls are for; without one they are
        outside the pools and count only against the role's budget (the guaranteed chain's construction)."""
        combined.opposite(side)
        pool = pool or (task.pool if task else None)
        deadlines = [d for d in (ctx.budget.deadline, task.deadline if task else None) if d is not None]
        settings = replace(ctx.settings, models_by_role=ctx.settings.models_by_role | self.models(side))
        budget = JobBudget(ctx.budget, self.pools, pool, min(deadlines, default=None))
        shared = {f.name: getattr(ctx, f.name) for f in fields(Context)}
        return JobContext(**shared | {"settings": settings, "budget": budget}, cast=self, side=side,
                          task=task.id if task else None)


class JobBudget(Budget):
    """One job's view of the run's budget: the same counters under the same lock, with a deadline of its own (setting it
    leaves parallel jobs alone). With a `pool`, A2's calls are limited by the pools and only counted in the budget, so
    the guaranteed chain's extra calls (which raise the budget's A2 limit) never enter development, nor the reverse."""

    def __init__(self, shared: Budget, pools: Pools, pool: str | None, deadline: float | None, who: dict | None = None):
        if pool is not None and pool not in A2_PURPOSES:
            raise ValueError(f"unknown pool {pool!r}: one of {A2_PURPOSES}")
        self.calls, self.used, self._lock = shared.calls, shared.used, shared._lock
        self.pools, self.pool, self.deadline, self.who = pools, pool, deadline, who or {}

    def pooled(self, role: str) -> bool:
        return self.pool is not None and role.split(":")[0] == "a2"

    def charge(self, role: str) -> None:
        if not self.pooled(role):
            return super().charge(role)
        if self.remaining_s() <= 0:
            raise BudgetExceeded("wall-clock budget spent")
        self.pools.charge(self.pool, **self.who)
        self.add(role, 1)

    def left(self, role: str) -> int:
        if not self.pooled(role):
            return super().left(role)
        return self.pools.left(self.pool)


@dataclass
class JobContext(Context):
    """Cast.context's Context. Every call's rows name its id, side and task; `calls` lists the answered ids, the exact
    evidence of who wrote or reviewed (answers()), which a time window cannot give when jobs run in parallel."""

    cast: Any = None
    side: str = ""
    task: str | None = None
    calls: list[str] = field(default_factory=list)

    @property
    def tags(self) -> dict:
        """What an OpenEvolve worker writes into its rows (fora.evolve_run); it makes the call ids itself."""
        return {"side": self.side, "task": self.task}

    def ask(self, role: str, messages: list[dict], **kw) -> str:
        """Context.ask, attributed. A call the provider never answered marks its side out and is refunded (bounded);
        a rejected or useless reply is neither."""
        side = combined.opposite(self.side) if role.split(":")[0] == "a5" else self.side
        tags = {"call": uuid.uuid4().hex, "side": side, "task": self.task}
        mine = self.budget
        if mine.pooled(role):
            tags["pool"] = mine.pool
        who = {"call": tags["call"], "side": side, "task": self.task, "role": role}
        budget = JobBudget(mine, mine.pools, mine.pool, mine.deadline, who)
        try:
            reply = Context.ask(replace(self, budget=budget), role, messages, tags=tags, **kw)
        except (llm.LLMError, BudgetExceeded) as error:
            cause = error if isinstance(error, llm.LLMError) else error.__cause__  # past the deadline ask() wraps it
            if getattr(cause, "outage", False):
                self._unanswered(role, side, [tags["call"]], str(cause))
            raise
        self.calls.append(tags["call"])
        self.cast.answered(side)
        return reply

    def settle(self, role: str, *, since: float) -> None:
        """After an OpenEvolve worker (its calls are charged already): its unanswered calls as ask() treats them, and
        its answered ids into `calls`."""
        mine: dict[str, list[dict]] = {}
        for row in _rows(self.record)[0]:
            if row.get("task") == self.task and row.get("side") == self.side and row.get("role") == role \
                    and row.get("call") and float(row.get("time") or 0.0) >= since:
                mine.setdefault(row["call"], []).append(row)
        self.calls += [call for call, rows in mine.items() if "error" not in rows[-1]]
        silent = [call for call, rows in mine.items() if all(r.get("outage") for r in rows)]
        if silent:
            self._unanswered(role, self.side, silent, "no answer inside the search worker",
                             out=silent[-1] == list(mine)[-1])

    def _unanswered(self, role: str, side: str, calls: list[str], why: str, *, out: bool = True) -> None:
        if out:
            self.cast.outage(side, time.time() + OUTAGE_S, why)
        for call in calls:
            if self.cast.pools.refund(role, call, why):
                self.budget.refund(role)


# -------------------------------------------------------------------------------------------------- stalls

# The outcomes that are the solver's own. A checker error, a host that slept, an unmeasured case, a provider outage and
# a verifier defect are not, whatever the case.
SOLVER_FAILURES = frozenset({INFEASIBLE, TIMEOUT, CRASH, MEMORY, NO_OUTPUT, TOO_LARGE, INVALID_JSON})


@dataclass(frozen=True)
class Attempt:
    """One measured attempt of a line of work. `failures`: (SHA-256 of the case's content, RunResult status) of its
    confirmed failures; never the message, whose wording changes. `progress`: it measurably improved on the attempt
    before it (fewer blockers, or a better score)."""

    writer: str
    strategy: str
    failures: frozenset[tuple[str, str]] = frozenset()
    progress: bool = False


@dataclass(frozen=True)
class Stall:
    switch: str  # "writer", or "strategy" once both sides failed on this one
    failure: tuple[str, str]
    avoid: tuple[str, ...]  # the sides that failed on it: Cast.writer(avoid=...)


def stall(attempts: Iterable[Attempt], repeats: int) -> Stall | None:
    """Whether the LAST of `attempts` (oldest first) is the `repeats`-th occurrence of one confirmed failure under one
    strategy without progress. Progress and a change of strategy start over; after a stall the next writer gets the same
    number of tries."""
    counts: dict[tuple[str, str], int] = {}
    writers: list[str] = []
    strategy, found = None, None
    for attempt in attempts:
        if attempt.strategy != strategy or attempt.progress:
            counts, writers, strategy = {}, [], attempt.strategy
        found = None
        failures = sorted(f for f in attempt.failures if f[1] in SOLVER_FAILURES)
        if failures and attempt.writer not in writers:
            writers.append(attempt.writer)
        for failure in failures:
            counts[failure] = counts.get(failure, 0) + 1
            if counts[failure] >= repeats and found is None:
                found = Stall("strategy" if len(writers) > 1 else "writer", failure, tuple(writers))
        if found:
            counts = {}
    return found


# -------------------------------------------------------------------------------------------- call records


def _rows(path: Path) -> tuple[list[dict], int]:
    """(the rows of a call record, how many lines are unreadable). A killed worker may leave a torn line; what it held
    is missing evidence, which answers() leaves out and accounting() counts."""
    if not path.is_file():
        return [], 0
    rows, unreadable = [], 0
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)  # fora.llm appends under the exclusive lock: never half a row
        lines = handle.read().splitlines()
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict):
            rows.append(row)
        else:
            unreadable += 1
    return rows, unreadable


def calls_made(*folders: Path) -> dict[str, set]:
    """Base role -> the ids of the calls in the folders' call records. Of a row without an id (an earlier version's)
    only an answer is surely a call of its own."""
    made: dict[str, set] = {}
    for folder in folders:
        for number, row in enumerate(_rows(Path(folder) / "calls.jsonl")[0]):
            call = row.get("call") or (None if "error" in row else (folder, number))
            if call:
                made.setdefault(str(row.get("role") or "?").split(":")[0], set()).add(call)
    return made


def answers(run_dir: Path, calls: Iterable[str]) -> dict[str, dict]:
    """Call id -> {role, side, task, model (requested), answered (the model that did), time} of the answered calls among
    `calls` (JobContext.calls). An id missing from the result has no recorded answer: whoever needs it holds."""
    wanted = set(calls)
    return {row["call"]: {k: row.get(k) for k in ("role", "side", "task", "model", "answered", "time")}
            for row in _rows(Path(run_dir) / "calls.jsonl")[0] if row.get("call") in wanted and "error" not in row}


def accounting(run_dir: Path, settings) -> dict:
    """What the call records (every calls*.jsonl below `run_dir`) say: "roles", per base role and side of the requested
    model, and "unreadable", the lines that could not be counted. Each entry:
    requests sent, answers, rejected replies, requests without a reply, retries (requests beyond a call's first), tokens
    spent and the seconds spent on requests and waiting between them. No money: the repository has no price source."""
    side_of = {config.family(model): side for side, model in config.paired_pair(settings.paired).items()}
    table: dict[str, dict[str, dict]] = {}
    unreadable = 0
    for path in sorted(Path(run_dir).rglob("calls*.jsonl")):
        rows, torn = _rows(path)
        unreadable += torn
        for row in rows:
            side = side_of.get(config.family(row.get("model") or ""), "other")
            entry = table.setdefault(str(row.get("role") or "?").split(":")[0], {}).setdefault(side, dict.fromkeys(
                ("requests", "answers", "rejected", "unanswered", "retries", "prompt_tokens", "completion_tokens"), 0)
                | {"request_s": 0.0, "waited_s": 0.0})
            entry["requests"] += 1
            entry["answers" if "error" not in row else "rejected" if "rejected" in row else "unanswered"] += 1
            entry["retries"] += int(row.get("request") or 1) > 1
            for name in ("prompt_tokens", "completion_tokens"):
                entry[name] += int((row.get("usage") or {}).get(name) or 0)
            entry["request_s"] = round(entry["request_s"] + float(row.get("seconds") or 0.0), 2)
            entry["waited_s"] = round(entry["waited_s"] + float(row.get("waited") or 0.0), 2)
    return {"roles": table, "unreadable": unreadable}
