# Combined runs: as built

One problem has one formulation, one working baseline, one development portfolio and one release decision. The design is
[FrontierOR-Fully-Combined-Architecture.md](FrontierOR-Fully-Combined-Architecture.md); this page maps it to the code
and fixes the interfaces between its parts.

The combined CLI uses [previous findings](REPEAT-RUNS.md) to choose improvement on known problems.
It starts [independent discovery](INDEPENDENT-DISCOVERY.md) for new problems. The launch protocol
freezes the choice. Both modes keep the incumbent as the control when eligible.
The [search and scoring guide](SEARCH-AND-SCORING.md) explains the protected improvement window,
iterative rewrites and feasibility recovery. The [scoring audit](SCORING-AUDIT.md) reports how often local
rankings picked the best submitted solver across eight problems.
The [A5 generator quality check and fresh confirmation](GENERATOR-QUALITY.md) cover the current
validation process. The experiment used revised copies of four problems' generators or settings.
The pilot checks its own generators on fresh draws. It does not import the experiment's generators
or scoring data automatically.

`python -m fora.run --combined [SLUG ...]` is a paired run ([ARCHITECTURE.md](ARCHITECTURE.md), "Paired runs") with
`[combined] enabled = true` under its own experiment id. The frozen protocol, pin, budget plan, sealed suites,
C5, registry and fallback chain use the paired runner. Combined promotion applies the
[ordinary-case loss tolerance and advisory extreme-case rule](PROTECTION.md). The two authors share one
team folder and have two isolated verifier folders.

```
<runs>/<slug>/<run id>/
  protocol.json launch.json pin.json budget.json dispatch.json     as in a paired run
  team/            the one development coordinator (state.json, calls.jsonl, reviews/, solutions/, cases/ ...)
    experience.md  previous findings frozen for this run, with the full record in experience.json
    research-plan.md  A0 priorities, preserved components, failures and questions
    literature/ejor.json  dedicated EJOR search, selected references and any retrieval gaps
    tasks.jsonl    the task queue's journal          (fora/tasks.py)
    pools.jsonl    the A2 pools' ledger            (fora/tasks.py)
    changes/       the accepted transitions          (fora/changes.py)
  verify-opus/     one A5 session of the opus side: its kit, verifier, tiny cases and sealed suites (a5_private/)
  verify-gpt/      one A5 session of the gpt side
  evaluator/       the team's private kit, how it was merged, its reviews' private evidence (a5_private/)
  final/           the one comparison, C5 and paired.json (its "experiment.mode" is "combined")
```

## Rules every part keeps

1. **One writer per change, reviewed by the opposite family.** Both families may write different changes of one solver.
   No writer approves its own change. A failed draft informs diagnosis but never becomes a parent.
2. **Nothing is approved by absence.** Missing coverage, a stale parent, a failed check, an unexpected model or an
   unavailable review holds the candidate. Deterministic tests alone never authorize a release.
3. **Sealed stays sealed.** Private tests, raw reviewer contexts, validation, C2 stress and final cases stay in the
   verifier folders and `final/`. A writer's prompt shows only disclosed cases, reviewed components and lessons.
4. **The mode is opt-in.** Ordinary paired runs keep their own prompts and selection thresholds.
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

- `Change` (one accepted transition): `kind ("root" | "change" | "merge" | "recomposed"), writer, writer_models,
  reviewer_models, call_ids, parents, parent, result, diff_sha256, reviews, review_record, authors, approval, checkpoint,
  evidence, protocol_digest`.
- `Ledger.of(run)` (or `Ledger(team_dir, pair, protocol)`): `accept(cand, *, writer, calls, review, checkpoint, evidence,
  parents=()) -> Change`, `root(settings, key, sha, *, reviews=()) -> Change`, `recompose(sha, cand) -> Change` (only the
  fixed loader differs), `coverage(sha) -> Coverage(sha, status, families, models, chain, problems, bundle)`, `rows()`,
  `text(sha)`. Each raises `Refused`, or `Damaged` for a ledger that cannot be trusted.
- `review_change(run, parent, cand, *, writer, ctx, merged=(), formulation=None, evidence=None, bind=None) -> Review`: the
  opposite family's review of the COMPLETE net change in a clean session; `ctx` is the writer's job context.
  `review_seed(run, key, sha, *, side, ctx, formulation=None, evidence=None) -> Review`: a recorded seed's, for `root`.
- `STATUS_CROSS = "cross-reviewed"`; `approve_mixed(...)`: C5A, called by `_Run.approve` when `_Run.accepted` is set.
- `displaces(settings, key, status_or_sha, incumbent) -> str | None`: why a candidate may not replace the incumbent; ask
  it about `attainable(settings, coverage)` before shortlisting.
- `unverified(settings, key, sha) -> str | None`: why a released solver's approval no longer stands on its changes.

### `fora/team_evidence.py`: verifiers, cases, required list

`run` is the team's coordinator, `run_dir` the run folder (the parent of `team/`).

- `private_context(ctx) -> Context`: the team's context (`evaluator`, `kit_runs`); build the coordinator on it.
- `prepare(run) -> Kit`: both isolated A5 sessions, each audited by the opposite family; the merged development kit.
- `combined.kit_folders(run_dir) -> tuple of folders`: always both verifiers, as `Context.kit_runs` takes them (fora/recompute.py judges).
- `defects(run_dir) -> {side: why}`, `holds(run_dir, problem) -> [why]`: verifier defects that hold decisions.
- `training_cases(run) -> [Case]`, `coverage_plan(run)`, `probe(run, solvers, required=, until=)`: both models' A6
  generators on one coverage plan.
- `Required(team_dir)`: `version`, `digest`, `cases`, `add(cases, why) -> version`, `missing(sha) -> cases not yet
  passed`, `passed(sha, report, cases=()) -> complete`, `failed(sha)`, `complete(sha)`, `kit()`: a pass at an older
  version is incomplete until the new inputs are covered.
- `block(run, required, cases, why)`, `reconcile(run, required)`, `triage(run, cases, report)`,
  `recheck(run, required, {label: Candidate})`: how cases enter the list and every solver is measured on it.

### `fora/team.py`: the development coordinator

`Team(coordinator._Run)`: `baseline_phase()` and `improve_phase()` over the parts above; writes the same
`state["paired"]` closing record as a track (`nominees`, `closed`, `calls_used`, ...), with `review_status` and the
change chain on every nominee.

### `fora/paired.py`, `fora/run.py`: launch and final step

`paired.track_names(settings)` is `["team"]` in a combined run; `paired.kit_sources(run_dir, settings) -> {name: folder}`
gives the folders whose kits and sealed suites finalize uses (the tracks, or the two verifier folders). A verifier folder
holds its kit (`a5_private/kit.json`), the suites it froze (run key `<slug>/<run id>/<folder>`, track `<folder>`) and
`state.json` with the opposite family's audit of its tests at `["paired"]["audit"]`.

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
  calling `recover()` would take the first one's tasks (and the first would get `Stale`). `resume()` also counts, for
  every role, the calls on record (the team's and both A5 sessions' `calls.jsonl`, by call id, less the refunds) where
  `state.json` was saved before them, and keeps A4's calls that A3 took over. Only a request in flight at the kill
  leaves no trace, except A2's, which are charged before they are sent.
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

`fora/changes.py`. Everything is recomputed from stored bytes, exact call ids and review files; nothing is taken from the
caller's word.

**Accepting a change.** `job = cast.context(ctx, task.writer, task=task)`; write with `job`; set `cand.parent` to the
accepted parent's candidate id (never a private draft's); `review = review_change(run, parent_sha, cand,
writer=task.writer, ctx=job)`; then `Ledger.of(run).accept(cand, writer=..., calls=job.calls, review=review,
checkpoint="C3", evidence={"passed": True, ...}, parents=[parent_sha])`. It refuses unless

- every named writer call has a recorded answer by the writer's pinned model, and the other family answered no author call
  of the same task (integration glue included);
- the review is a PASS by the opposite pinned model, bound to exactly this result, these parents, this diff and this
  protocol, and the prompts it answered contained every hunk. The recorded reply is parsed again: an edited record does
  not help. A change over 40,000 characters is reviewed in up to 8 parts; a larger one is refused;
- no new line contains characters a reviewer cannot see, and every parent is itself covered.

**Roots.** A program written from nothing (reviewed whole); a recorded solver that is eligible and has an independent or
cross-reviewed approval; another recorded solver after `review_seed` by a family outside its recorded authors, or by both
when both wrote it. Unknown authorship is never a root.

**Coverage.** `coverage(sha)` verifies every step back to its roots again. Its authors are those of every step and of
every row that gives the same bytes, so code of both models never becomes one model's by being entered again. One family:
"independent" is attainable. Both: "cross-reviewed". Any problem: no status, and the candidate holds.

**C5A.** After the deterministic checks pass, a solver of one family gets one complete review by the opposite model. One
written by both gets a separate critique of the whole program by each model: both must PASS, about these bytes and their
parent, each answered by the model asked. The approval is then "cross-reviewed". It is "independent" only when
`[combined] third_reviewer` also approves the whole program; that reviewer cannot overrule a veto. With `[release]
independent_review = "require"` and no third reviewer, a mixed solver holds. A recorded solver without verified changes
of both families gets the outside review alone. Every approval shows the whole program; one over 240,000 characters
holds.

**Protection.** A cross-reviewed solver never displaces an independently approved incumbent: `displaces()` says so before
shortlisting (a missing or unknown status displaces no incumbent either), and `registry.publish` and `registry.rollback`
refuse it (`registry.displaced`), without any incumbent too under `independent_review = "require"`. A solver released
before statuses were recorded can still return by a rechecked rollback. Identical bytes keep their stronger approval
(`registry.kept_status`); only a new independent approval raises a status.

**Recorded.** `<team>/changes/`: `ledger.jsonl` (hash-chained, fsynced), `head.json`, `programs/`, `objects/` (diffs and
review packages). `reviews/CR-<n>.json` with a binding of `"scope": "change"`: it names one change's writer and is never
read as the authorship of the whole program. The chain travels with released bytes as `evidence/changes.json` and is
verified again at a historical recheck, a rollback, a submission's build and verification, and as a root. An incumbent
released with changes that no longer verify (`changes.unverified`) is refused by the package builder: suspend it,
and the fallback chain fills the entry, flagged. It never returns by rollback. Releases that name no changes (older,
paired) are not affected. A stored program is matched against every version of the fixed loader (`engine.LOADERS`);
`DEFAULT_HOOKS` and `FAMILY_GUARD` have no earlier versions, so changing either would break this check.
A fallback designation names missing independence among its unresolved points; a designation is no approval.

Limits:

- The ledger is tamper-evident, not signed: a process that may rewrite every file could forge all of it.
- Calls prove who worked on a task, not that the bytes came from their replies. The caller must declare as a parent every
  program whose code the writer was shown; an undeclared copy would hide its author.
- For a merge the reviewer sees the net change from the first parent; the other parents count for coverage and authorship.
- Authors are the writers of code. Who wrote the formulation is not counted.
- An incumbent whose approval predates review statuses is not "independent" on record, so this rule does not protect it.

## Verifiers, cases and the required list

`fora/team_evidence.py`; tests in `tests/test_team_evidence.py`.

**Two sessions.** Each `verify-<side>/` is a coordinator folder with its own context, call record, log and private
files, no research memory, "a5" on that side's pinned model and "audit" on the opposite one. It gets the specification
only. A session may use a third of the team's A5 calls; every call is also charged to the shared pool. `test_audit`
(with its one correction) audits each kit. The verifier is then tested on both kits' enumerated tiny cases
(`a5_private/self-test.json`, bound to its code and its own kit's cases). Without a published checker, a kit
with no settled tiny case draws new ones once per preparation (a resume tries again, within the session's calls); a
verifier still without one is examined on the other kit's, and one that no case tested is defective.

**Verifier defects.** The author and auditor must match their pinned models or accepted aliases. The
[independent objective checks](INDEPENDENT-OBJECTIVE.md) require explicit verdicts even on bad inputs. The pilot
and final comparison use A5's self-tested `kit.json`. A conflicting coordinator copy, missing audit, unresolved
finding or incomplete self-test disqualifies that verifier. Both verifiers must qualify without a published checker.
One is sufficient alongside a published checker. A verifier defect never counts against a solver.

**The shared kit.** Tiny cases, private stress, regressions and invariants of both, one per canonical content
(`suites.hashes`). Both sessions enumerate every tiny case. On a conflict the best solution the judge accepts decides;
when none is accepted the case is excluded and reported (`evaluator/a5_private/merge.json`, state `verifiers`). Only
tiny cases and disclosed regressions are written to the team folder. Private stress names can appear in the team's own
solution reports, as in a track, never in a prompt.

**Exposure.** `register` puts every development input and its generator in the suite store and refuses one it cannot
record. The four validation suites (two per session) are frozen after that. Just before use, `suites.Store.available`
and `_Run.labelled` (`suites.honest`) check them against the record again.

**The required list** (`team/required.json`; sealed, locked, replaced atomically) has one entry per canonical input. A
case enters only with a witness the judge accepted under the active specification. A new input or stricter limit
advances the version. A result needs the published checker's verdict or, without one, agreement from at least
two verifiers. Each row in an explicit batch must identify one input in that batch. `recheck` runs each candidate
and the control on what it has yet to pass. A confirmed feasibility failure of the same bytes stays. A
checker error, host sleep or missing row is run again once, then waits as `unmeasured`. A timeout on at most two cases
of a batch is also run again once, and the second run decides. A damaged or lost list, input or
witness raises `Damaged`. A quality gap is training evidence.

**One coverage plan** (`team/cases/coverage-plan.json`): both ends of size, density and tightness, optional fields and
constraint families, symmetry, misleading choices. The first side's generator writes to `cases/`, the second's to
`cases/<side>/` after being told, by feature, what is uncovered. `probe` runs both adversarial loops against each solver
once per SHA-256, within the deadline; a loop that measured nothing is `incomplete`. Each round's inputs are on the
exposure record before the solver runs on them. Every feasibility failure of a loop is required, whatever sample
(`[data.adversary] keep`) joins the training cases; a lost measurement is taken again once; still lost, it is
reported and counted as `held`, and neither blocks a solver nor is tried again. Calls stay within the team's A6 ceiling.

**Limits.** Symmetry and misleading choices are covered on the generators' own reported measures, not verified. An A6
side without a generator leaves its cells uncovered: reported, not a hold.

## The team coordinator

`fora.team.Team` is `fora.coordinator._Run` with four things of its own; every checkpoint, gate, search and comparison is
inherited. Outside this class the coordinator changed in few ways: each A1-A4 call goes through `_Run.author`, and the
rules of C1 (`C1_HOLD_ADVANCES`) and of a combination's parts (`component_blockers`) can be set apart.

**Who writes** (`author`, `write`). Each author call is a task of the queue. What it returns is a private *draft*:
`state["drafts"]` names its writer, its model calls and the accepted program it started from. A repair stays with the
draft's writer. After a repeated failure, or when that writer's provider is out, the other side takes over from the last
*accepted* version, never from the draft; without one it builds from the formulation. A3's and A4's work belongs to the
sides of the phase and is not handed over: when that side is out, the phase ends without it.

**Who reviews** (`review`). Always the side opposite the writer, in a context of its own. While that provider is out the
draft is held (`state["pending"]`) and other work goes on. When the provider is back it is reviewed first, for the purpose
it was written for (as the baseline, as a repair or as a different method), from the checkpoint it waited for. The
formulation's C0 comes before any draft. A nominee's C3 or C4 is asked again on its recorded comparison
(`<run>/evaluator/a5_private/waiting/`), after a restart as well; one of a phase that was killed is dropped, because the
phase starts again.

**The formulation** (`refused_formulation`, `formulation_held`). A1's answers must come from the writer's pinned model,
so that C0 is the opposite one's. Without a C0 PASS nothing is built. The one exception is a C0 that waits for a
provider: drafts may be written meanwhile, and none is accepted before C0 passed. A HOLD whose open points are A1's asks
A1 for a revision, like a REVISE. When C0 ends as REVISE after the last revision, or as HOLD, the phase ends unresolved;
the next phase asks once more, and after that the final step's chain gives the problem its flagged fallback. A refused
revision leaves the last approved version (`a1/approved.json`) in force. Programs accepted under an earlier approved
version stay accepted.

**C1.** A new build goes on to C2 only with C1's PASS; a HOLD ends its method, as a HOLD at C2 does. A repair of an accepted
or recorded solver starts at C2, whose cases include C1's.

**Outages.** No short outage ends a phase: the inputs, a seed's review and a baseline's review wait for the provider, up
to the development deadline. A search is not handed over; it ends with what it found.

**What counts** (`settle`). A draft becomes a program that others may build on when, in this order: it passes the public,
tiny and gate cases and the present required list; its parent is accepted; the opposite family passes its complete net
change; the ledger accepts it. If the required list moved meanwhile, the checks run again. This happens at a PASS of C2, C3
or C4. A draft that becomes part of another program (H in HC or HR) passes its own C3 first (`hand_off`); while
that review waits, HC waits with it. A REVISE at C3 or
C4 stays with those bytes: they are not asked about again and nothing is built from them. `freeze` refuses a baseline that
is not accepted.

**Parts and combinations.** HC must beat H and C on development cases by more than `min_gain`, not only their parent. HR must
win its ablation, as in a paired run.

**The flow.**

1. *Formulation* starts from one academic dossier, a review of public implementations and the same frozen summary
   of earlier work for both authors. A1 identifies what to preserve, what to change after a failure and what to
   test next. Two proposals are written independently, then reconciled. The opposite side reviews the result at C0.
2. *Baseline* starts from the approved formulation. Both models may work on their own team's drafts.
   Discovery keeps earlier programs outside development. When two methods fail the same blocking constraint, A1 can revisit
   the research and propose a new design once, subject to C0. The team can repair its own strongest candidate.
   With `--mode improvement`, the team may adopt the eligible incumbent after checks or
   repair a recorded solver. The source review, authorship and loader rules for inherited solvers still apply.
   The first wave gets up to 55% of development time. If it ends without an approved solver, the original
   writer can use up to six A3 trials on its own failed draft. The resulting draft starts again at C1.
3. *Defence* (`defend`), before the first search and after every phase: both A6 generators against the baseline and every
   nominee, then all of them and the control on what the required list gained. A counterexample that a reviewer reproduced
   enters the list the same way. Under the default policy, all A6 defeats including unsampled probes
   stay advisory. A baseline that fails a required case is repaired first.
4. *Quality search* starts from an accepted program passing the whole list. When nothing passes, not even a different
   method, it starts from the accepted baseline, and only a variant that passes the list can be nominated. A3 tries structural rewrites,
   combinations and refinements. A4 explores mathematical improvements. The two writers swap roles in
   the next phase, which can use a verified alternative after a stall. An interrupted phase starts again.
5. *A different method* uses the existing `alternative` pool at most once. A stall or failure can trigger it.
   On a repeat run an approved alternative from a previously unbuilt family can also use this pool after successful
   search. The working baseline stays unless it is defeated. Only inheritance mode consults the incumbent's
   recorded formulation.
6. *Shortlist* (`close_track`): at most `[combined] nominees` distinct programs, each accepted and none failing the present
   list, which is brought up to date once more, with its review status and changes. A case that came too late to be
   measured (`unmeasured`) is a gate of the final comparison. A side whose probe never finished is named (`unprobed`).

**Limits.**

- The phases run one after the other; only A3 and A4, the two proposals and the evidence sessions run in parallel.
- A pinned incumbent without editable source is a control only: the team does not migrate it.
- In inheritance mode a review can refuse a recorded seed, in which case the team builds afresh.
- One side writes the literature dossier; both read it, or both go on without one when that stage fails. Each proposal
  has its own files (`a1/<side>/`).
- When H is nominated while HC still waits for a review, HC is withdrawn without one: a line has one nominee.
- Two methods of one family under different names count as different: the plans' texts are not compared.
- A handoff's checks leave out the private stress cases; C2 and the final step run them.
- The team runs no fallback chain. The final step does, on its own suites and reserve.

## Launch, final step and round scheduling

**Launch.** A problem runs one coordinator process per phase, in `team/` (`coordinator.runner_of` picks `fora.team.Team`).
No role of the team has a default model: outside a job `settings.models(role)` raises `config.Unassigned`. A verifier
folder's A5 is its side's pinned model, audited by the opposite one (`combined.models`).

**Budget.** `paired.declare_budget` plans as for two tracks (reserves first, the same work levels and shortfalls). Its
call ceilings are `tasks.ceilings`, its nominee slots `[combined] nominees`, and it reserves two approvals. 540 minutes
is the launch profile of `fora.preflight`, not a default. So are the advanced strategies: a plain `fora.run --combined`
has no ALNS, relaxation or hybrid (no variant R or HR) and says so when it starts; `fora.preflight --combined` prints
the full command, and the pilot uses the same profile. The frozen protocol binds what was launched. At a 300 s time
limit the full work level does not fit it.

**Coverage first** (`fora/round.py`). Every baseline phase is dispatched before any improve phase, problems without an
eligible solver first. The clock rule: a problem's clock stops only while it waits between the waves. `pause.json` and
`resume.json` are written once, bound to `dispatch.json` and to each other, and `round.clock` alone derives both
deadlines from them. An interrupt during a phase stops no clock. A damaged record moves no deadline and holds the run.
`--round-minutes N` ends the round: no deadline passes it, C5's and the fallback chain's extra time included
(`round.capped`), and no C5 or construction starts after it. A problem still without a solver then only gets a
designation of what exists, on the public and required cases, within the watchdog's 15 minutes. A run that launched keeps
the end its frozen protocol names.

**Resume.** A final step that finished is not repeated when its comparison was decided and the problem has an eligible
solver, or a designated one that passes every public case (`paired.settled`). It is repeated when nothing or only a last
resort is in place, when the comparison was held, or when nobody judged the winner: C5 could not be completed or the
approval could not be obtained. A veto is a verdict and stays. `python -m fora.paired finalize SLUG --run-id ID` always
compares again.

**Final step** (`paired.finalize`).

- Kits and sealed suites come from both verifier folders. The pilot and final comparison both call
  `team_evidence.shortlist_holds` before opening validation. A missing or changed required-list digest or too few
  sound verifiers holds the entire comparison. The final step keeps an eligible incumbent or runs the guaranteed
  chain when there is none.
- Without a published checker, both verifiers must agree (`paired.kit_runs`). A replay outside the run
  (`recompute.latest`) takes the newest run with a complete, sound pair; a later partial run never lowers the count.
  While no run has one, nothing is measured, so no rollback passes.
- The team's required list joins the kits' and the registry's (`team_evidence.required_kit`): the comparison and C5 run all
  of it.
- `paired.promotion_policy` caps the allowed per-case score drop at `[combined] drop_tolerance` (0.01) in a combined
  run, and extreme cases only advise ([PROTECTION.md](PROTECTION.md)). Both ordinary and combined gains still have to clear their noise and minimum-gain thresholds. The matched pilot uses the same
  strict rule for both arms. The run records the effective limit in `final/paired.json` under `policy.worst_drop`.
- Among qualified programs, the matched mean orders contenders using equally weighted validation inputs
  and stronger checked references. The record also shows how many inputs distinguished the contenders.
  The [portal audit](SEARCH-AND-SCORING.md) is a separate read-only check against completed submissions.
- A candidate that `changes.displaces` refuses (against an eligible incumbent, or under a strict review rule without one)
  leaves the shortlist. It is measured with the time C5 does not need and recorded under `apart`; it never wins. A
  recorded solver whose release would hold for the same reason is skipped and gets no reserved slot
  (`paired.recorded_bar`).
- C5 uses the model opposite the winner's authors, if there is one, with that verifier's kit unless it is defective.
- C5 checks each native report and each requested Docker replay against the expected case names, kinds and time
  limits. Missing, duplicate or unexpected results hold approval. The Docker settings still determine which cases
  run in the image. The default profile requests all public, final and known-feasible regression cases.

**A round cut short.** If the team never closed, nothing is released. An eligible incumbent stays. Otherwise the guaranteed
chain ranks the team's own solvers with the registry's, and constructs one while none passes every public case. The same
holds after a finished comparison without an eligible solver. Without an active designation, the best solver known
is designated before any construction and replaced by a better one, so a final step that is killed leaves a solver in
place. The team's solvers count only if its baseline phase ran under the protocol frozen at launch. A run whose protocol
fails authentication gets nothing new.

**Host.** Per problem at most 12 solver runs at once (8 of search, 4 of the verifiers) against 16 for two tracks, each
under the engine's memory cap. `--concurrency` counts problems here and tracks in a paired run, so 2 matches a paired 4
and the default is half of `[run] concurrency`.

**Report.** The summary gives each problem's state (eligible, fallback, unresolved), its review status and an equal-problem
mean of Q: a local estimate, in which an unresolved problem counts 0.

**Rehearsal and archive.** `python -m fora.preflight --combined [--cold] [--concurrency N]` checks a launch offline and
prints its command. `python -m fora.submission verify DIR --complete` also checks the size limit, the imports and that
every problem has a solver.
