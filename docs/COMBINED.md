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
    calls-pool.jsonl  the A2 pools' ledger           (fora/tasks.py)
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

- `Task` (frozen dataclass): `id, kind, role, strategy, writer, reviewer, parents (tuple of sha256), required_version,
  inputs (tuple of names), deadline, pool, expected`; status lives in the journal.
- `Queue(team_dir)`: `add(...) -> Task`, `next(ready=...)`, `start(task)`, `commit(task, *, result, parents,
  required_version)` raising `Stale` when a declared parent or the required version moved, `fail(task, why, cause)`,
  `open()`; journal-backed, so a resume sees every task and re-opens those a killed process left running.
- `Pools(team_dir, policy)`: `charge(pool, purpose) -> str` (the pool charged; the flexible pool and unused optional
  calls go to feasibility first), `left(pool)`, `refund(...)` for a request the provider never answered, `summary()`.
- `Cast(settings, team_dir)`: `writer(role, *, avoid=(), prefer=None) -> side`, `context(ctx, side, *, pool=None) ->
  Context` (a job's context: every author role on `side`'s pinned model, "a5" on the opposite one),
  `outage(side, until)`, `available(side)`, `pending` (bounded drafts awaiting review, served first on recovery).
- `accounting(run_dir) -> dict`: attempts, answers, rejections, retries, tokens and waiting per role and side.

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

## Changes and review status

## Verifiers, cases and the required list

## The team coordinator

## Launch, final step and round scheduling
