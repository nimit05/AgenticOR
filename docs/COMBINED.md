# Combined runs: as built

One problem has one formulation, one working baseline, one development portfolio and one release decision. The design is
[FrontierOR-Fully-Combined-Architecture.md](FrontierOR-Fully-Combined-Architecture.md); this page maps it to the code
and fixes the interfaces between its parts.

`python -m fora.run --combined [SLUG ...]` is a paired run ([ARCHITECTURE.md](ARCHITECTURE.md), "Paired runs") with
`[combined] enabled = true` under its own experiment id. The frozen protocol, pin, budget plan, sealed suites,
comparison rule, C5, registry and fallback chain are the paired runner's. What replaces the two author tracks is one
team folder and two isolated verifier folders:

```
<runs>/<slug>/<run id>/
  protocol.json launch.json pin.json budget.json dispatch.json     as in a paired run
  team/            the one development coordinator (state.json, calls.jsonl, reviews/, solutions/, cases/ ...)
    tasks.jsonl    the task queue's journal          (fora/tasks.py)
    pools.jsonl    the A2 pools' ledger            (fora/tasks.py)
    changes/       the accepted transitions          (fora/changes.py)
  verify-opus/     one A5 session of the opus side: its kit, verifier, tiny cases and sealed suites (a5_private/)
  verify-gpt/      one A5 session of the gpt side
  final/           the one comparison, C5 and paired.json (its "experiment.mode" is "combined")
```

## Rules every part keeps

1. **One writer per change, reviewed by the opposite family.** Both families may write different changes of one solver.
   No writer approves its own change. A failed draft informs diagnosis but never becomes a parent.
2. **Nothing is approved by absence.** Missing coverage, a stale parent, a failed check, an unexpected model or an
   unavailable review holds the candidate. Deterministic tests alone never authorize a release.
3. **Sealed stays sealed.** Private tests, raw reviewer contexts, validation, C2 stress and final cases stay in the
   verifier folders and `final/`. A writer's prompt shows only disclosed cases, reviewed components and lessons.
4. **The mode is opt-in.** Every hook in a shared module is guarded by `combined.enabled(settings)`; with it off, a
   paired run's behaviour, records and prompts are unchanged.
5. **Reserves come first.** Comparison, retries, C5, approval and fallback time are never spent on development.
6. **Unreadable evidence holds or is reported.** It is never read as "no failure" or "approved".

## Interfaces

Sides are `config.SIDES` ("opus", "gpt"); models are resolved from the pinned pair, never named in code. SHA-256 values
are of the composed solver (`_Run.sha_of`).

### `fora/tasks.py`: queue, pools, casting

- `Task` (frozen dataclass): `id, problem, kind, role, strategy, writer, reviewer, parents (tuple of sha256),
  required_version, inputs (tuple of names), expected, deadline, pool, avoid, replaces`; status lives in the journal
  (`Queue.board().entries[id]`). `kind == REVIEW` is done by the reviewer side, every other kind by the writer side.
- `Queue(team_dir)`: `add(...) -> Task`, `take(ready) -> Task | None` (chooses and starts in one step),
  `commit(task, *, result, parents, required_version)` with the parents and version in force now, raising `Stale` when
  one moved, `reissue(task, why, **changes) -> Task`, `fail(task, why, cause)`, `release(task, why)`, `open()`,
  `recover()`; `Damaged` for a journal that cannot be read completely.
- `Pools(team_dir, policy)`: `charge(purpose, *, call=None, **who) -> str` (the pool charged), `left(purpose)`,
  `baseline(feasible, why)` (which side of the borrowing rule applies), `refund(role, call, why) -> bool`, `summary()`.
  Purposes: "build" (construction and repair), "alternative", "integrate".
- `Cast(settings, team_dir)` (holds `.queue` and `.pools`): `resume(budget)` once per phase, `writer(role, *, avoid=(),
  prefer=None) -> side` (`NoWriter` when both are out), `context(ctx, side, *, pool=None, task=None) -> JobContext`,
  `ready` (for `Queue.take`), `outage(side, until, why)`, `answered(side)`, `available(side)`, `pending`, `hand_over()`.
- `JobContext.calls`: the ids of the job's answered calls; `answers(run_dir, ids) -> {id: {role, side, task, model,
  answered, time}}` (an id without an answer is missing: hold).
- `stall(attempts, repeats) -> Stall(switch, failure, avoid) | None`; `ceilings(settings)`: the team's calls per role
  for budget.json; `accounting(run_dir, settings) -> {"roles": {role: {side: ...}}, "unreadable": n}`.

### `fora/changes.py`: accepted transitions and review status

- `Change` (one accepted transition): `kind ("root" | "change" | "merge"), writer, writer_models, reviewer_models,
  call_ids, parents, result, diff_sha256, checkpoint, review_record, evidence, protocol_digest`.
- `Ledger(team_dir)`: `root(...)`, `accept(...)` (refuses a self-review, an unreviewed or partial change, a review
  bound to other bytes, a parent without coverage), `coverage(sha) -> Coverage(status, families, chain, problems)`.
- `review_change(run, parent, cand, *, writer, ctx) -> Review`: the opposite family's review of the COMPLETE net change
  in a clean session, split into fully reviewed parts when too large.
- `STATUS_CROSS = "cross-reviewed"`; `approve_mixed(...)`: C5A by both models separately, either may veto.
- `displaces(settings, key, sha_or_status, incumbent) -> str | None`: why a candidate may not replace the incumbent.

### `fora/team_evidence.py`: verifiers, cases, required list

- `prepare(run) -> Kit`: both isolated A5 sessions, each audited by the opposite family; the merged development kit.
- `verifiers(run_dir) -> list`: both verifier implementations (the judge without a published checker uses them).
- `probe(run, solvers)`: both models' A6 generators on one coverage plan.
- `Required(team_dir)`: `version`, `cases`, `add(cases, why) -> version`, `missing(sha) -> cases not yet passed`,
  `passed(sha, report)`: a pass at an older version is incomplete until the new inputs are covered.

### `fora/team.py`: the development coordinator

`Team(coordinator._Run)`: `baseline_phase()` and `improve_phase()` over the parts above; writes the same
`state["paired"]` closing record as a track (`nominees`, `closed`, `calls_used`, ...), with `review_status` and the
change chain on every nominee.

### `fora/paired.py`, `fora/run.py`: launch and final step

`paired.track_names(settings)` is `["team"]` in a combined run; `paired.kit_sources(run_dir, settings)` names the folders
whose kits and sealed suites finalize uses (the tracks, or the two verifier folders).

## Tasks, pools and casting

`fora/tasks.py`. Both journals are append-only with numbered rows. Each operation is one transaction under the file's
lock (read everything, decide, append, fsync), so threads, processes and a resume decide from the same record. A torn,
renumbered or shortened journal raises `Damaged`; so does one that lost a task or pooled call named in `calls.jsonl`.

**A phase.** `cast.resume(ctx.budget)`, then in each worker thread: `task = cast.queue.take(cast.ready)`, `job =
cast.context(ctx, task.writer, task=task)`, the work with `job`, then `commit`, `fail`, or `release` when the provider
is out. For a review the context is still the change's writer's: its "a5" is the opposite model.

- **Commit.** Only against the declared parents and required version. Otherwise the offered result is kept in a `stale`
  row and `reissue(task, why, parents=..., required_version=...)` declares the work again, naming what it replaces.
- **Kill.** `recover()` re-opens what an earlier process left running, with a `reopen` row; the second time the task
  fails as "interrupted". The earlier process can no longer commit it. One process per phase is assumed: a second one
  calling `recover()` would take the first one's tasks (and the first would get `Stale`).
- **Pools** (`pool_order`). Without a verified feasible baseline, build may take build, flexible, alternative, integrate
  in that order and optional work only its own pool. With one, build takes build and flexible; optional work takes its
  own, then unused build, then flexible. A job with a pool is limited by the pools and only counted in the budget.
  Without one, A2 counts against the role's budget: the fallback chain's extra calls, which stay separate.
- **Refunds.** A call the provider never answered (429, 5xx, 408, timeout, no connection, 401, 403 on every request:
  `LLMError.outage`) is recorded and given back, at most 8 times per role and run (`REFUNDS`), then charged like any
  other. A refused request and a rejected or useless reply stay charged.
- **Casting.** Writers alternate per role from the journal's last task of that role. A1 and A3 start on "opus", A2 and
  A4 on "gpt", so A3 and A4 start apart. When `writer()` returns a side in `avoid`, it was the only one available:
  change the strategy.
- **Outage.** Such a call marks its side out for 5 minutes (`OUTAGE_S`); any answer from it ends the outage.
  `hand_over()` re-issues the side's open writing to the other side, never a review, A5's work or work the other side
  stalled on. While a reviewer is out, writing starts only while drafts waiting for it (or being written) number fewer
  than `pending_reviews`. `take` always serves reviews first.
- **Stall.** `stall_repeats` occurrences of one confirmed failure (case content and `RunResult` status) under one
  strategy without progress: switch the writer, or the strategy once both sides failed on it. Only the solver's own
  outcomes count (`SOLVER_FAILURES`). The caller leaves out failures that are not confirmed.
- **Recorded.** `tasks.jsonl`: add, start, commit, stale, fail, release, reopen, outage, answered. `pools.jsonl`: open,
  charge, refund, baseline. Rows of `calls.jsonl` made through a job also carry `call`, `request`, `waited`, `side` (the
  one that answers), `task`, `pool`, and `outage` when unanswered, including the A3/A4 search workers' rows.

Limits: `fora.llm` itself waits out a rate limit for up to 15 minutes before a call counts as unanswered. The search
workers' calls are refunded after the worker ends. `accounting()` reports tokens, not money (the repository has no price
source), and not the pause after a call's last failed request.

## Changes and review status

## Verifiers, cases and the required list

## The team coordinator

## Launch, final step and round scheduling
