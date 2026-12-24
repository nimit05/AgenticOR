# Build contracts: five-agent architecture (branch `five-agent-architecture`)

The design is `docs/FrontierOR-Agent-Architecture.md`. Read it in full first. This file fixes how the
pieces fit, so that several people can build them in parallel. Where this file is silent, follow the
design document.

## Ground rules

1. **Built from scratch.** Do not read, copy or import anything from `/Users/garvitsihag/frontierOR/AgenticOR`
   (its `main`, its `multi-agent-pipeline` work, its runs). You may read the official starter toolkit
   (`starter/`), OpenEvolve's source (`.venv-evolve/lib/python3.12/site-packages/openevolve/`) and the
   published problem data (`data/`).
2. **General, never per problem.** No code, prompt or setting may name or special-case a problem slug.
   Everything must work for unseen problems (Stage 1 has ~40, Stage 2 new ones without published checkers).
3. **Generated algorithm code is never hand-edited.** Every solver line comes from a recorded model reply.
   Fixed framework text (the hooks and loader in `fora/engine.py`) is concatenated mechanically.
4. **Secrets.** The model key is read from `FORA_LLM_KEY`. Never print it, log it or write it to a file.
5. **Own your files.** Edit only the files assigned to you below (plus new files you create under your
   own prefix and your tests). If a shared contract must change, do not edit it: say so in your final
   report. Do not `git commit`; the lead commits.
6. **Offline tests only.** Unit tests use the fake model (`llm.set_responder`, `tests/support.Script`).
   No live model calls, no Docker in unit tests (Docker gate tests may skip when Docker is missing).
   Keep test time limits small (2-5 s).

## Environments

| Name | Interpreter | Runs | May import |
|---|---|---|---|
| Framework | `starter/.venv/bin/python` (3.14) | coordinator, A1, A2, A5, instances, docker gate, run CLI | all of `fora`, `frontieror` (starter toolkit) |
| Evolve | `.venv-evolve/bin/python` (3.12) | `python -m fora.evolve_worker job.json` (A3, A4 OpenEvolve) | `openevolve`, and only the standard-library modules `fora.types`, `fora.engine`, `fora.llm`, `fora.safety`, `fora.evolve_worker` |
| Algorithm | `ctx.python` = `.envs/python-3.14-*/venv/bin/python` | candidate `solve.py`, published checkers, A5 verifier and brute force, generators, `cut_validator.py` | numpy, scipy, pandas, networkx, ortools, pulp, highspy, pyomo |

Run tests from the worktree root: `starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_<x>*.py' -v`.
Stdlib-only modules must also import under `.venv-evolve/bin/python` (`fora.strategy`, `fora.alns`, `fora.ablation`
and `fora.relaxation` among them).

## Module ownership

| Owner | Files |
|---|---|
| lead (done) | `fora/types.py`, `fora/config.py`, `fora/llm.py`, `fora/engine.py`, `fora/problem.py`, `fora.toml`, `tests/support.py`, `tests/fixtures/` |
| INFRA | `fora/safety.py`, `fora/memory.py`, `fora/literature.py`, `fora/dossier.py`, `fora/docker_gate.py`, `fora/instances.py`, `tests/test_infra_*.py` |
| A1A2 | `fora/agents/a1_formulation.py`, `fora/agents/a1_literature.py`, `fora/agents/a2_programmer.py`, `tests/test_a1a2_*.py` |
| A5 | `fora/agents/a5_checker.py` (+ any `fora/agents/a5_*.py` helper scripts), `tests/test_a5_*.py` |
| SEARCH | `fora/agents/a3_evolution.py`, `fora/agents/a4_research.py`, `fora/evolve_worker.py`, `fora/agents/cut_validator.py`, `fora/relaxation.py`, `fora/agents/relaxation_probe.py`, `tests/test_search_*.py`, `tests/test_relaxation.py` |
| COORD | `fora/coordinator.py`, `fora/run.py`, `fora/track_lines.py` (a paired track's line schedule: primary line, protected search windows, shares), `docs/ARCHITECTURE.md`, `README.md`, `tests/test_coord_*.py`, `tests/test_paired_lines.py` |
| TRACKS | `fora/tracks.py` (two-track runs, cross step, model bindings), track resolution in `fora/config.py`, `fora.toml [tracks]`, `tests/test_tracks.py` |
| COMBINED | `fora/combined.py`, `fora/tasks.py`, `fora/changes.py`, `fora/team_evidence.py`, `fora/team.py`, `fora/round.py`, `fora.toml [combined]`, `docs/COMBINED.md` (its contracts), `tests/test_combined*.py`, `tests/test_tasks.py`, `tests/test_changes.py`, `tests/test_team*.py`, `tests/test_round.py` |

The stub of every module states its signatures and behaviour. Keep the signatures. You may add private
helpers and optional keyword arguments.

## Shared API (already implemented)

- `fora.types`: `Case` (kinds `public | tiny | train | validation | adversarial_validation | stress | regression`), `Problem`
  (`spec_text()` is all a fresh agent may know), `RunResult`/`Report` (statuses, `quality(direction, refs)`
  = mean official score with failures 0, `time_share()`), `score()` (official eq. 1), `Formulation`,
  `Requirement`, `Method`, `Candidate` (`id` = hash of solver + strengthening), `Finding`, `Review`
  (PASS/REVISE/HOLD), `Kit` (A5), `Strengthening` (A4), `Budget`, `BudgetExceeded`, `Context`.
- `ctx.ask(role, messages)` is the only way agents call a model: charges `ctx.budget`, uses the role's
  model list from `fora.toml`, records the call in `<run>/calls.jsonl`. Roles: `a1`..`a5`, `generator`,
  `literature` (A1's literature stage; `[literature]` section, defaults to A1's models);
  sub-roles like `a5:verifier` count against `a5`.
- `fora.llm`: `extract_json(text)`, `extract_code(text)`, `set_responder(fn)`; `chat(...)` for the
  OpenEvolve workers (they have no Context; record to the job's calls file). Every answered call records
  `answered` (the model id the endpoint says answered: an alias or a server-side fallback shows there); a test
  responder may return `(text, usage)` with `usage["answered_model"]`. Role `audit` (paired runs) is the
  opposite-model audit of A5's tests (`fora.agents.a5_audit`).
- `fora.engine.compose(solver, strengthening, loader=)`: `loader` only to reproduce an old release
  (`engine.LOADERS`: "current" = `engine.LOADER_VERSION` "compact-1"; "legacy-2" from commit 78ce7e5 until the
  compact serialization; "legacy-1" before 78ce7e5); `has_loader(text)`: a source with a `__main__` block is never a
  solver body and is never composed again. The current loader writes the answer as COMPACT JSON (separators ","
  and ":", no indentation; `allow_nan=False`; numpy values through `tolist`), built in one `json.dumps` call and
  written once (no partial file when a value cannot be serialized); earlier loaders wrote ", " and ": ", so the same
  answer could exceed the 16 MiB limit (StockSim 14e906614129: 20,709,117 bytes spaced, 13,893,474 compact). A
  change of the loader text moves the replaced text into `engine.LEGACY_LOADERS` under a new name (old releases
  must reproduce byte for byte) and gives the new one a new `LOADER_VERSION`.
- `fora.wrappers.recognize(text, sha256=)` (plan task 2): the ONE recognition of composed bytes, by a versioned table
  of known wrapper formats (`wrappers.TABLE_VERSION`, `wrappers.FORMATS`): `fora-compact-1`, `fora-legacy-2`,
  `fora-legacy-1` (engine.DEFAULT_HOOKS + body + one of engine.LOADERS) and `legacy-generate-cuts-1` (the earlier
  pipeline's `def generate_cuts(instance): return []` hook + body + the starter toolkit's `frontieror.tools.DATA_LOADER`,
  frozen byte for byte as `wrappers.STARTER_DATA_LOADER`). Outcome `recognized` only when exactly one entry frames the
  bytes, the body is not itself wrapped (no `__main__` block, no known header or footer again) and recomposing it with
  that entry reproduces the ENTIRE byte sequence and its SHA-256 (and the recorded one, when given); otherwise
  `unknown` (replay only, or A2's recorded migration), `ambiguous`, `double-wrapped`, `empty`, `mismatch` (a changed
  byte) or `unreadable`. `source` is the editable solver text for engine.compose: a fora body as is, a legacy body
  WITH its header (it calls `generate_cuts`, which fora's hooks do not define); the original bytes stay what is
  measured and released. `coordinator.recovered_body` delegates to it. A change of fixed text is a new entry and a new
  `TABLE_VERSION`; recognition never changes eligibility, a suspension or a verdict.
- `fora.registry.requalify_loader(settings, key, dry_run=)` (reviewer P0; `python -m fora.registry
  requalify-loader [SLUG ...] [--dry-run]`, and every paired run at its pin: `requalify_at_pin`, `[paired]
  requalify_loader`, default true; `pin.json` "requalified"): every recorded solver whose failure evidence on the
  current regression suite is an answer over the size limit (`failure_evidence` class `too_large`: the failure's
  own detail, else a run attached to its record, else the class the case was recorded with) and whose editable
  source reproduces its exact bytes (its recorded candidate, else the mechanically recovered body) is recomposed
  with the current loader into NEW bytes, recorded as a candidate AWAITING QUALIFICATION with its provenance
  (`recomposed_from`, `loader`, `loader_from`, why; evidence `recomposition.json` with `format`, `prefix_sha256`,
  `identical_before_loader`, `prepended`; authorship inherited from the original). Only fixed framework text
  changes: a fora format keeps every byte before its loader; a foreign one (plan task 9: `legacy-generate-cuts-1`,
  `fora.wrappers.recompose`) keeps its own hook and body verbatim after fora's `DEFAULT_HOOKS`; and no name the
  changed text binds may be one the solver reads (`wrappers.rebound`: e.g. the earlier loaders' module globals),
  else "not recoverable". Never eligible, qualified or the incumbent there; the
  original keeps its record, failures and suspension; the token does not move. Only a comparison qualifies it
  (every hard gate, authorship established) and only a win with C5's independent review publishes it. Idempotent;
  a recomposition already recorded keeps its own standing (a suspended one is never offered again); `dry_run` reads
  only. StockSim (live registry, on a copy): `14e906614129...` (fora-legacy-1) -> `9ac89cd0acfb1725b428c1ba7e48ca57
  be0df6d82795ea4519209198c8d78611`; `f3246e824cc7...` (legacy-generate-cuts-1) -> `6fba55fb0641ca2ca8215b5c0386376c
  c62edd241c4d8159bfb68d48c5e18e84`.
- `fora.registry.released(settings, key, sha)` and `repaired_release(settings, key, sha)` (plan task 9): whether
  bytes were ever a release (a publish, eligible or rollback event, else a publication record), and whether a
  recomposition is a reproducibly repaired release candidate (above, `deferred.json`); read only.
- `fora.registry.verify_recomposition(settings, key, sha)` (plan task 9): the exact-byte check of a recorded
  recomposition: its bytes derived again from the ORIGINAL's stored bytes (hash-checked) by the same route and the
  loader it recorded, compared byte for byte with its stored bytes; its recorded candidate must compose to them.
  `coordinator.archived_versions` excludes a recomposition that fails it (no comparison measures it) and records
  `recomposed_from` and `exact` on the entry it offers.
- `fora.engine`: `compose(solver, strengthening=None)` → exact `solve.py` text;
  `evaluate(source, cases, slug=, python=, checker=, workers=, keep=)` → `Report` (kept solutions under
  `keep/<case>.json` when `keep` is given); `run_helper(python, script, args, timeout=)` for scripts run in
  the algorithm environment; `check(python, checker, instance, solution)` → (status, message, objective).
- `fora.dossier`: `section(run_dir, "a1"|"a2"|"a3"|"a4", method=)` → the literature dossier's prompt section
  for that author ("" without a dossier; never for A5); `Method.sources` lists the dossier ids (L1, ...) a
  method follows.
- `fora.problem`: `load(dir)`, `load_all(data_dir, slugs)`, `instance_stats(path)` (structural summary
  for prompts; never send raw instance data).
- `fora.config.load()` → `Settings` (`models(role)`, `reasoning`, `budget`, `data`, `run`, paths).
- `fora.strategy` (plan task 10; standard library only): `[strategy]` settings (`settings`, `enabled`, `allowed`,
  `freeze`), the strategy plan (`parse_plan`, `valid`, `plan_digest`, `plan_for`, `primary`), the edit-boundary check
  (`boundaries`), the selection for a search (`select`, `job_record`, `candidate_plan`), the prompt sections
  (`a1_section`, `a2_section`, `a3_section`, `a4_section`, `plans_section`, `a5_section`) and the protocol entry
  (`protocol_entry`). See "Strategy plans" below.
- `fora.alns` (plan task 11; standard library only): the alns variant's contract and reward rules (`A2_CONTRACT`,
  `A3_EVOLUTION`, `a2_section`, `a3_section`, `job_section`), the static layout (`layout`, `gaps`, `rejected`),
  development programs (`develop`, `configured`, `equal_weights`, `wanted`) and diagnostics (`diagnostics_of`,
  `case_record`, `summarize`, `collect`, `artifact`, `development_row`, `improvement`). `fora.ablation`: the timed
  development comparison (`compare`, `adaptive_vs_fixed`, `program`). See "ALNS" below.

## Generated solver contract (A2 writes it; A3 must preserve it)

The competition's rules (frontieror-challenge.com/docs/main/submission-format and /scoring) decide when a solver
must stop and answer: the limit is 10 s, 60 s or 5 min by the problem's time class, whatever the instance's size;
"the sandbox stops the algorithm when it runs out", and "an algorithm still running at its time limit is stopped and
the instance scores 0, even if it has already written a solution"; "give your algorithm a time budget a few seconds
under `--time-limit`, write the solution file and exit" (`SANDBOX_TIMEOUT_S` equals `--time-limit`). Memory is 4 GB
with no swap (going over ends the run), the solution file at most 16 MiB (`fora.engine.MAX_SOLUTION_BYTES` =
16 x 1024 x 1024 = 16,777,216 bytes, the official toolkit's `frontieror.constants.MAX_SOLUTION_BYTES`; a larger file
is the measured failure `too_large`, recorded with its size and never checked; issue 20), 256 processes and threads,
1,024 open files; only /work/out and /tmp (64 MB) are writable.

A solver body is Python source that:

- defines `solve(instance: dict, time_limit_s: int) -> dict` returning the solution-schema object with a
  numeric `objective_value` recomputed from the returned decisions (the checker rejects a mismatch);
- has no `__main__` block, CLI, file or network access (the fixed loader is appended by `engine.compose`);
- **keeps a time budget measured from process start**: its first two lines are `import time` and
  `_START = time.monotonic()`, before every other import (so the clock covers interpreter start-up, imports and
  reading the instance), and `solve` stops improving and returns by
  `deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)` (`fora.engine.time_budget`:
  10 s -> 8 s, 60 s -> 53 s, 300 s -> 269 s); the rest of the limit is for writing the answer and exiting.
  Why this formula: 5% of the limit is the comparison's runtime-margin gate (`[selection] min_margin`); 1 s covers
  what no deadline check inside `solve` controls (start-up before the first line, writing up to 16 MB (the loader's
  one-call compact `json.dumps`: about 0.1 s for 14 MB, where chunked `json.dump` took 1.5 s), interpreter exit);
  another 5% covers the overrun of the last step, which grows with the limit (a MIP or CP-SAT call given the
  remaining time returns late, a move started just before the deadline, timer noise on 2 shared vCPUs); for the
  10 s class this is 2 s, "a few seconds"; the floor of half the limit keeps reduced screen limits positive;
- **is anytime at any size**: there is no size cap; it reaches a feasible answer first with a construction whose
  cost grows (near) linearly with the instance, then improves while time remains, keeping the best feasible
  solution, so that every instance, however large, is answered before the deadline. Expensive parts are bounded by
  the time left (solver time limits, sampling, decomposition, skipping a model that would not finish); an answer is
  never skipped because an instance is large. A1's methods state this (`Method.anytime`, required);
- **exits cleanly**: `solve` returns one dict, the loader writes it once and the process exits with code 0; it
  stays under 4 GB, keeps the answer under 16 MB, and writes no files. It returns the best feasible solution
  found so far and never raises: every phase is guarded and a feasible fallback is kept throughout;
- **is feasibility-first**: it always writes a schema-valid answer within the limit, and its first phase
  obtains a feasible solution by a construction that honours **every** hard constraint family of the
  statement, optional ones included (flags, nullable blocks, side or base constraints that the public
  examples may leave out): an exact feasibility model (CP-SAT, HiGHS MIP with a simple objective), a
  constraint-aware greedy with repair, or a dedicated feasibility search. It reserves time for this phase
  and improves only afterwards. It never returns empty decisions unless the instance is proven infeasible
  (with no proof it returns the best attempt). A1's methods state their feasibility strategy
  (`Method.feasibility`, naming the constraint requirement ids it honours); A2's prompt carries the rule as
  contract point 4a, with the dossier's construction and repair ideas;
- **keeps a validated answer** (contract point 4b; issues 04, 19, 20): it constructs a COMPLETE answer first
  (every decision field filled, every required entity covered) and runs its own validation over every hard
  requirement before keeping it; every improvement step works on a copy and replaces the kept answer only after the
  copy validates, so a step that fails, raises or runs out of time leaves the last validated answer in place.
  Never return an unchecked final construction attempt: with time short it returns the last validated answer, and
  with none it validates the last attempt and returns the one with the fewest violations. Time for recovery (repair
  or a feasibility model) is set aside before improvement and grows with the input; every recovery model accepts
  the whole instance (no fixed cap on items, requests or rows: split or decompose instead). Optionally it prints
  one stdout line `FORA_PROGRESS feasible <seconds since _START> <objective>` when the first validated answer is
  kept; the engine records it as `RunResult.first_feasible_s` (diagnostics only; no other printing);
- limits solver threads to 2 (HiGHS `threads`, CP-SAT `num_workers`);
- does not import both `highspy` and `ortools` (the pinned Linux wheels cannot be loaded together in the
  official image; `scipy.optimize.milp` uses its own bundled HiGHS and is fine with either);
- marks the parts worth evolving with `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` (one or more blocks).
  Input parsing, output reconstruction, feasibility validation and objective recomputation stay OUTSIDE
  the blocks (the start clock too);
- keeps `solve(instance, time_limit_s)`; a solver that draws random numbers may add ONE optional keyword parameter
  `seed` with a default (the existing seed convention: the released loader calls `solve(instance, limit)`, evaluation
  reruns pass `seed=` through `engine.compose(seed=)`, `selection.takes_seed`). A strategy (ALNS, relaxation, hybrid)
  is written into the body itself: no runtime dependency on `fora` or a new package, under the same safety allowlist;
- for the alns variant (plan task 11; "ALNS" below) also follows the ALNS contract and layout: `ALNS_CONFIG` in an
  EVOLVE-BLOCK, `ALNS_STATS` outside, `solve(instance, time_limit_s, seed=0)`, and NO printing at all (not even the
  optional `FORA_PROGRESS` line): its development diagnostics are read from `ALNS_STATS` by development runs only.

Checks: `a2_static.clock_gaps` (no module-level monotonic start clock, one taken after a third-party import, or one
never read) and `a2_programmer.late_gaps` (a run that answered but ended after `time_budget(limit)` + 1 s, i.e. 90% of
the limit, on the first public case or a gate case) are contract gaps A2 repairs while its budget allows. The
evaluation is the sandbox's: the engine times the whole process and a run still going at its limit is a TIMEOUT
(score 0, a feasibility failure on a known-feasible case) even if it wrote an answer, at any instance size; it caps
memory (4 GB), open files (1,024) and the answer (16 MB); the Docker replay at C5 adds the read-only file system,
the 64 MB /tmp and the 256-process limit; the comparison requires 5% of the limit unused on every timed run.

**MIP-based solvers** (`Method.uses_mip`) must also define, so that A4 and A5 can work with the model:

- `VARIABLES: str`, the variable families and their naming, e.g. `"x[k,a]: commodity k uses arc a"`;
- `export_model(instance) -> dict`, the same MIP the solver builds, without cuts:
  `{"sense": "minimize"|"maximize", "objective": {name: coef}, "constant": float,
    "variables": {name: [lb, ub, "C"|"I"]}, "constraints": [[{name: coef}, lo, hi], ...]}`
  (`lb`/`ub`/`lo`/`hi` may be `null` for infinite);
- `to_variables(instance, solution) -> {name: value}`, mapping a solution-schema object to model values;
- a root cutting-plane loop: after solving the LP relaxation, for `r` in a few rounds call
  `cuts = separate(instance, point, r)` with `point = {name: lp value}`, add every returned cut as a row,
  re-solve, stop when no cuts are returned or the round's time share is used, then solve the MIP in the
  remaining time. `separate` is defined by the engine's default hooks (returns `[]`) and may be replaced
  by an A4 module; the solver must not define it and must ignore exceptions raised by it.

**Cut format**: `(coefs: dict[str, float], sense: "<=" | ">=" | "==", rhs: float, family: str)`.

An **A4 strengthening module** defines only `separate(instance, point, round_index)` (plus private
helpers), with its evolvable logic inside EVOLVE-BLOCKs, and is appended after the solver by
`engine.compose(solver, strengthening)`.

**Family tags (issue 15).** Every cut's `family` must be one of the families the module declared. The fixed validator
reports every family it sees; a module whose cuts on the checked instances carry an undeclared family, or whose
family is refuted or not completely checked, is rejected before C4, and only a family with A5's reviewed proof
(verdict "sound", assumptions covered, no gaps) is admitted. The validator's `checked` counts only certified or
refuted cuts; a cut skipped for time or left without a certificate is `open`, one never certified `unchecked`, and
either leaves the family not completely checked. A run that checked nothing because `separate()` raised, or the
validator itself failed, before any family produced a cut (`fora.types.cut_run_inconclusive`; plan task 12) is
INCONCLUSIVE: `a4_research.certify` marks every family `"inconclusive"` (rejected before C4, like `"refuted"` and
`"incomplete"`: `coordinator.REJECTED_CHECKS`) and the search's evaluator gives the module fitness 0 with the reason as
an artifact. At run time the admitted module is restricted to its
admitted families: at admission the framework appends `_FORA_ADMITTED_FAMILIES = ("<family>", ...)` to the module
(`a4_research.restrict`; A4 never writes it), and `engine.compose` then appends a fixed guard (`engine.FAMILY_GUARD`)
that wraps `separate`: a cut that is not a 4-tuple/list with a `str` family among the admitted ones is dropped before
the solver sees it. Solvers keep calling `separate(instance, point, r)` unchanged.

## Strategy plans (implementation plan task 10; `fora/strategy.py`, `[strategy]`)

A further ranked method never reaches search (the first frozen baseline ends method cycling), so the strategy a
search follows is attached to the method: `Method.strategy`, a plain dict, `{}` for none. `Formulation.to_dict` leaves
an empty plan out and the field is hidden from `repr`: a legacy record loads with empty plans and serializes byte for
byte as before.

**Schema** (`strategy.parse_plan`, `PLAN_VERSION` 1; A1's reply key `"strategy"` of a method):

| Field | Type | Rule |
|---|---|---|
| `version` | int | 1 (added by the parser) |
| `selected` | str | one of `families`, and allowed in this run (`strategy.allowed`) |
| `families` | list[str] | applicable families, best first, from `FAMILIES` = constructive, exact, local-search, alns, decomposition, hybrid; each must "fit" in `considered` |
| `considered` | list[{family: str, fits: bool, why: str}] | exactly one row per family of `FAMILIES`, in that order: why it fits or why it was skipped |
| `requirements` | list[str] | requirement ids the search keeps satisfied (non-empty, known ids) |
| `construction` | str | the feasible construction the search starts from |
| `decisions` | list[str] | editable decisions (non-empty) |
| `moves` | list[{name: str, cost: str}] | moves with their evaluation cost; at least one for local-search, alns, hybrid |
| `separable` | list[str] | constraint requirement ids that decompose by entity |
| `coupling` | list[str] | constraint requirement ids that link entities (pricing candidates, plan task 12); disjoint from `separable`; at least one for decomposition, hybrid |
| `recovery`, `stopping`, `resources` | str | recovery to a fully validated answer; stopping criteria; resource estimate |
| `experiment` | {hypothesis, baseline, measure, abandon: str} | all four required (the baseline and the abandonment rule) |

**Switches** (`fora.toml [strategy]`, all off by default; the current behaviour is the control): `plan` (plans with the
control families constructive, exact, local-search), `alns` (adds alns), `relaxation` (adds decomposition), `hybrid`
(adds hybrid; needs alns and relaxation), `seed` and `repeats` (the variants' seed schedule `seed .. seed+repeats-1`,
used by the five-variant development ablation of plan task 13: "Hybrid" below).
Any experiment switch implies `plan`. A malformed section raises `strategy.StrategyError` at the run start
(`_Run.__init__`). The run's settings are fixed in state.json `"strategy"` at its first ENABLED use; later phases and
resumes use them (also through `ctx.settings`). With every switch off nothing is recorded.

**Who gets the plan** (only when on; the plan of the method in use):

- A1 (`formulate`, `revise`): `strategy.a1_section` (STRATEGY_FORMAT with the allowed families and the time available)
  after the reply format, and the failure history as evidence; `parse_formulation(strategy=)` validates every plan and
  requires one on the rank-1 method; a revision that leaves a plan out keeps the method's earlier plan (checked again).
- A2 (`build`, `repair`, `repair_feasibility`): `strategy.a2_section(method)`: the plan after the method section and
  `A2_RULES` after the contract (for the alns variant followed by `alns.A2_CONTRACT`, whose layout gaps A2 repairs:
  "ALNS" below); the candidate records `metrics["strategy"]` (variant, method, plan_sha256, plan, requirements,
  parent, origin).
- A3: the coordinator selects per search (`_Run.strategy_selection` -> `strategy.select`: the plan of the parent's
  method in the line's formulation, then in the track's reviewed formulation, else the primary plan of the first with
  any; `"control"` without a plan, for a family disabled in this run, or for a parent without safe edit boundaries)
  and passes `strategy=` to `a3.evolve` (every round) and `a4.research`. `a3.build_job` puts `strategy.a3_section`
  (the plan in full) in the components and strategy levels and records `job["strategy"]` (`strategy.job_record`:
  variant, parent (the job's seed program), line_parent, seed, configuration {selected, plan_sha256, method, source,
  phases, safe}, why); `a3.select` copies it with the phase and the plan into each candidate's `metrics["strategy"]`,
  although the candidate inherits its parent's method name. An alns search also gets `alns.A3_EVOLUTION` in every
  level and `job["strategy"]["alns"]` ("ALNS" below).
- A4 (`seed_module`, `research`): `strategy.a4_section`: coupling and separable constraints and recovery, guidance
  only (cuts must still be valid; no pruning or optimality claim); `job["strategy"]` likewise. A plan that selects
  `decomposition` opens A4's decomposition path (plan task 12, below).
- A5: C0 `strategy.plans_section` (every method's plan; findings owned by A1); C1-C4 `strategy.a5_section` (the plan
  in the candidate's `metrics["strategy"]`, else its method's plan) with the safety rules; the review evidence keeps
  the plan digests.

**Edit boundaries** (`strategy.boundaries`): safe when the body parses, its EVOLVE-BLOCKs are well formed and each lies
between top-level statements or inside one, the monotonic start clock and `solve` are outside every block, no block
inside `solve` encloses one of its `return`s, and no top-level definition named for validation or objective
recomputation is inside a block or holds one. A parent without safe boundaries stays a control: its search gets no
plan; a migration is a separately reviewed child (A2, then C2), never an edit of the parent.

**Protocol** (`strategy.protocol_entry`, the paired protocol's `"strategy"`): `settings`, `enabled`, `families`
(all, control, allowed), `budgets` (the existing roles a1-a5 and their `[budget]` call limits; no new role, no extra
call; `repeats`), `templates` (full SHA-256 of every model-facing strategy template and of the family table), `seeds`
(variant seeds, the search seed rule, the solve seed convention), `disabled` (what every switch off leaves unchanged,
`alns` included); the template digests include the ALNS templates, layout and development tail (`alns.TEMPLATES`).
Malformed settings are recorded under `invalid`, never raised.

## ALNS (implementation plan task 11; `fora/alns.py`, `fora/ablation.py`, `[strategy] alns`)

The framework writes no solver code: an ALNS solver is A2's reply and its evolution A3's replies. `fora.alns` is the
framework's side of the **alns variant** (a method whose strategy plan selects `alns` while `[strategy] alns` is on;
`alns.VARIANTS` = alns and, plan task 13, hybrid: "Hybrid" below, `alns.SWITCHES` names the switches each needs). With
`alns` off nothing below happens.

**A2** (`build`, `repair`, `repair_feasibility` of an alns method; `a2_programmer._strategy`): `alns.A2_CONTRACT`
follows the strategy rules after the solver contract. Its points: (A) an internal search state with fast incremental
checks and one complete validator; three states apart (current, best partial repair, saved = best fully validated) and
the saved answer never mutated during a trial; (B) feasibility first: missing mandatory decisions, then violations;
related, random, high-cost and bottleneck removals; greedy, regret, ejection and time-bounded exact repairs; linked
decisions removed and reinserted together; an escape path from a poor construction; (C) after the first feasible answer
the statement's objective with a configurable acceptance rule and bounded diversification, the saved answer replaced
only on a fully validated, recomputed improvement, a periodic full recomputation and drift rejection; (D) every local
model, copy and restart bounded by the time left, an expensive neighbourhood shrunk or abandoned without losing the
saved answer, every existing limit kept, and **no printing at all** (not even the optional `FORA_PROGRESS` line);
(E) the layout below. `alns.gaps(code)` (the layout problems, and initial weights that are not all equal) are contract
gaps A2 repairs like the others while `[budget] repairs` allows (`a2_programmer._alns_gaps`).

**Layout** (`alns.layout(code)` -> {ok, problems, config, operators, control, seeded, blocks}; static):

| Item | Rule |
|---|---|
| `ALNS_CONFIG` | one module-level dict literal INSIDE an EVOLVE-BLOCK with `CONFIG_KEYS`: `adaptive` (bool; False keeps the initial weights fixed), `weights` ({operator: positive number} for every removal and repair operator; all equal in A2's build = the equal-weight control), `floor` (exploration floor, in (0, 1)), `reaction` and `decay` (in [0, 1]), `segment` (update interval, moves >= 1), `remove` ([smallest, largest] share, 0 < smallest <= largest <= 1), `acceptance` ({"rule": ..., parameters}), `restart` (moves >= 0); read by solve() when it starts |
| `ALNS_STATS` | a module-level name OUTSIDE every block, cleared and filled by solve(): `operators` {name: {attempted, accepted, repaired, improving, seconds}}, `first_feasible_s`, `first_objective`, `best_objective`, `last_improvement_s`, `moves`, `restarts`, `drift` (optionally `errors`) |
| inside blocks | operator choice, rewards and weight update, neighbourhood size, acceptance, restart policy, the removal and repair operators |
| outside blocks | `_START`, input parsing, construction, incremental checks, complete validator, objective recomputation, the main loop with the three states and the saved answer, the drift check, output |
| `solve` | `solve(instance, time_limit_s, seed=0)` (the existing seed convention) |
| never | `print` anywhere; the marker `FORA_ALNS_STATS` |
| `ALNS_CONFIG["pricing"]` | plan task 13, optional in an alns body (validated when present), required and enabled in a hybrid that integrates prices (`layout(code, priced=True)`, `gaps(code, priced=True)`): `enabled` (bool), `priced` (operator names of `weights`, never all of them), `share` (the priced operators' largest joint selection probability, in (0, 1)), `refresh` ({`every`: moves >= 1, `min_left`: share of the search window in [0, 1)}); `alns.unpriced(code)` is the override that switches it off |
| `ALNS_STATS["pricing"]` | plan task 13: `enabled`, `priced`, `refreshes`, `skipped` (for lack of time), `failures`, `fallback`, `seconds`, `contested`; `alns.parse_pricing`, and `summarize` reports `pricing`: refreshes, skips, failures, fallbacks and the priced operators' moves apart from the unpriced ones |

**A3** (`a3.build_job` with an alns selection): `alns.A3_EVOLUTION` in EVERY level (what to evolve: operator choice,
weights, neighbourhood size, acceptance, update interval, restart policy; the reward rules: feasibility progress per
second before the first answer, direction-correct improvement per unit time after it, an exploration floor, stale
rewards discounted, weights reset per instance; the start from the equal-weight control) and `job["strategy"]["alns"]`
(`alns.job_section`: `diagnostics: true`, the levels, the seed program's layout and whether its weights are the
control). The evaluator rejects before running a child of a parent with a valid layout whose own layout is broken
(`alns_layout` artifact, fitness 0), as it rejects unsafe code. Existing role (`a3`) and call limits only; the fitness
is unchanged.

**Development diagnostics** (`alns.develop`, `alns.collect`). Only a development program reports them:
`develop(source)` appends `DEVELOPMENT_TAIL` inside the composed program's `__main__` block AFTER `_fora_main()`; once
solve() returned and the loader wrote the answer, it prints the solver's `ALNS_STATS` as one stdout line
`FORA_ALNS_STATS <json>` (non-finite numbers as null, at most `STATS_CHARS` characters, operators trimmed to the
busiest; it never raises). `alns.diagnostics_of(row)` reads the last such line from the run's log tail and
`collect(rows, direction)` -> {version, cases: {case: case_record}, summary} keeps, per case, the time to the first
feasible answer and its objective APART from the improvement after it (direction-correct, to the checker's final
objective) and its duration, moves, restarts, drift, errors and the moves by operator. Who calls `develop`:
`fora.evolve_eval` for the full evaluations of an alns A3 job (`alns.wanted(job)`; screens run the plain program),
which stores the result in the evaluation record (`"alns"`, then result.json's programs and the candidate's
`metrics["alns"]`) and shows `alns.artifact` to the model; and `fora.ablation`. Nothing else: C1-C5, references,
comparisons, release, rollback, recheck, replay, the fallback ranking and the package run `engine.compose(body)` with
the fixed loader, which never reads `ALNS_STATS`. The submitted bytes cannot carry diagnostics: the body may not
print or contain the marker (layout), cannot read the environment or files (fora.safety), and `ALNS_STATS` is the
adaptive mechanism's own memory (rewards need attempts, outcomes and seconds per operator) that nothing in the
released program reports; the tail runs after the answer is written, so the answer cannot depend on it (the answer
bytes of `compose(body)` and `develop(compose(body))` are identical). A paired line's development table (`nominate`
rows) shows `alns.development_row(candidate)` for a candidate that carries `metrics["alns"]` (enabled runs).

**Comparison** (`fora.ablation`, plan task 11; plan task 13 adds variants): `compare(variants, cases, *, slug, python,
checker, direction, baseline, seeds=(), retries=1, workers=1, keep=None, evaluate=engine.evaluate)` with `variants`
name -> {body, strengthening?, overrides? (an `ALNS_CONFIG` update, `alns.configured`)}. Every variant runs the same
cases with the same limits (equal time), seeds and engine caps through `selection.measure` (round 0 without a seed,
then one round per seed for a seeded solve(); alternating order; unmeasured rows rerun for every variant) as a
development program (`ablation.program`). Result: `rows` (variant, round, seed, case, status, objective, seconds,
peak_mb, output_bytes, first_feasible_s from ALNS_STATS or the solver's FORA_PROGRESS line, first_objective,
improvement, improvement_s, moves, operators), `summary` per variant (feasibility rate, first feasible time apart from
the improvement, objectives per case, runtime, memory, output size, operators), `paired` per variant against the
baseline over every (round, case) both measured (matched official scores with the baseline's objective as reference,
wins, losses, worst, feasibility only one reached, difference in time to first feasible), `limits`, `seeds`, `caps`,
`order`, `retried`, `incomplete`, `attempts`. `adaptive_vs_fixed(body, cases, ..., fixed_weights="initial"|"equal")`
is the plan task 11 question: `{"adaptive": True}` against `{"adaptive": False}` (optionally every weight 1.0) on the
same body, the fixed variant the baseline; it is an API no phase runs. Plan task 13's five-variant ablation
(`ablation.five`, "Hybrid" below) runs in a paired line's development comparison with `[strategy] hybrid` on, its
time in the launch plan.

**Protocol**: `strategy.TEMPLATES` includes `a2_alns`, `a3_alns`, `alns_development` (the tail) and `alns_layout`, so
the paired protocol's `strategy.templates` binds them; `strategy.DISABLED["alns"]` states the disabled behaviour.
**Test assets**: `tests/fixtures/alns/pdp_alns.py` (a hand-written reference ALNS body: standard library only, safe,
safe boundaries, valid layout) on `tests/fixtures/problems/toypdp` (minimize) and `toypdpmax` (maximize, optional
requests), with a checker; `tests/test_alns.py`.

## Lagrangian relaxation and recovery (implementation plan task 12; `fora/relaxation.py`, `[strategy] relaxation`)

A4 has two interfaces that never mix: `Strengthening` with `separate(instance, point, round_index)` for certified valid
inequalities (unchanged), and a DECOMPOSITION PROPOSAL for pricing, multiplier updates, primal recovery and any bound
claim. A4 never writes solver code: A2 integrates an approved proposal into the generated body through a recorded reply.

**Eligibility** (`a4.paths(parent, selection)`): `cuts` = `a4.applicable` (a MIP export and the `separate()` hook);
`decomposition` = `a4.decomposition_applicable`: the parent's strategy selection follows a `decomposition` plan (the
relaxation switch on, coupling constraints named, safe edit boundaries); no MIP export needed. `_Run.searches` runs the
proposal and then the cut search (when it applies too) in A4's thread (`_Run.a4_paths`), all charged to A4's share;
A3 gets A4's iterations and calls only when neither path applies. `nominate_reserve(decomposition=)` reserves `R`, and
so does the launch-time work plan (`track_lines.work_plan(decomposition=)`, from `paired.track_work` when the
relaxation switch is on).

**Proposal** (`relaxation.parse_proposal`, `PROPOSAL_VERSION` 1; A4's reply to `relaxation.PROPOSAL_FORMAT`, role
`a4:decomposition`, at most two attempts with feedback):

| Field | Rule |
|---|---|
| `sense` | the problem's direction |
| `coupling` | [{requirement, orientation `<=`/`>=`/`==`, expression, multiplier}]: constraint requirements of A1's plan `coupling`; normalized for minimization (`g(x) = a.x - b <= 0` or `b - a.x <= 0` with a nonnegative multiplier, `h(x) = a.x - b = 0` with a free one); a multiplier domain that contradicts the orientation is rejected |
| `retained` | every other constraint requirement (kept in X) |
| `feasible_set` | the retained set X |
| `subproblems` | [{name, decomposes_by, method, accuracy `exact`/`approximate`/`heuristic`, pool `full`/`restricted`}] |
| `recovery` | {algorithm: `repair`/`reroute`/`reject`/`reassign`/`restricted-master`, description, keeps_best: true} |
| `steps` | {initial (finite), rule, bounded, gap_based} (gap-based only with a bound claim) |
| `stop` | includes `time` and `numeric` (also `stagnation`, `zero-residual`, `iterations`) |
| `claims` | [{kind `lower-bound` (minimize) / `upper-bound` (maximize) / `pruning` / `optimality`, statement, basis `exact-subproblems`/`independent`, justification}]; a claim on inexact subproblems is `guidance`; pruning or optimality needs a bound claim |
| `argument` | the mathematical argument (required with claims) |

Each version has its own `version` and full SHA-256 (`proposal_digest`); `proof` is `guidance`, `claimed`, `proved`,
`rejected` or `refuted`. The artifact record (`a4.proposal_record`, `research/<line>/decomposition/proposal-v1.json`)
adds the actual author (`author.models`: the models that answered A4's calls), the parent, the plan and its digest, and
the optional model program (`relaxation_model(instance)` -> {model in export_model's shape, relaxed row indices,
requirement ids}; optionally `claimed_bound(instance, prices)`), safety-checked with entry `relaxation_model`.

**Admission** (`_Run.admit_decomposition`, `research/<line>/decomposition-<n>.json` with every version): a claim resting
on inexact values is removed as `guidance`; the others are checked on A5's tiny cases with proven optima
(`a4.check_bounds`: the model program runs in the algorithm runtime through `fora/agents/relaxation_probe.py`; the
framework enumerates the declared model exactly with `relaxation.check`: `dual <= optimum <= feasible cost` for
minimization, reversed for maximization, no claim beyond the exact dual at its prices, the model's optimum equal
to the independent one, orientations as declared; tolerance `relaxation.TOLERANCE`, relative 1e-6); a refuted claim is
removed as `refuted`, an unchecked one as `guidance` (fail closed). C4 (`a5.review_decomposition`, role
`a5:decomposition`, `relaxation.REVIEW_TASK`) reviews the version left, through `_Run.review` with the opposite-family
binding bound to that version's SHA-256 (`artifact_sha256`, `artifact` "decomposition proposal"). Not PASS: a
hypothesis, no variant. PASS: a remaining claim becomes `proved` only with A5's verdict "sound", its assumptions covered
and no gaps (`_proof_of`) on valid checks; otherwise it is removed as `rejected` before any variant is built. A2
integrates the final version (`a2.integrate_decomposition`, role `a2:decomposition`, `relaxation.A2_RULES`: a price is
never a hard constraint or an unverified pruning rule; only proved claims may prune, stop early or drive a gap-based
step); the candidate (origin `A2+A4`, the parent's reviewed cut module kept unchanged) records
`metrics["decomposition"]` (sha256, version, proof, claims allowed, removed claims, C4 record, boundaries) and
`metrics["strategy"]` (variant `decomposition`).

**Competition**: variant `R` in the development nomination and the standalone comparison; its C3 review carries the
proposal as evidence and binds `proposal_sha256` and `proposal_review`, and `a5.review_candidate` shows any candidate
with `metrics["decomposition"]` the integrated version and what to check in the code (`relaxation.c3_section`,
template `C3_CHECK`: no price as a hard constraint, no removed claim acted on, full validation, bounded steps); a candidate claiming another proposal version
is blocked. Finalize (`paired.decomposition_reasons`) admits an `R` nominee only with its line's admitted final
version, every remaining claim proved and an independent C4 PASS bound to the reviewed version. The ablation
(`_Run.attribute`) attributes a failure that disappears in the parent to A4. Only checker-accepted original decisions
are scored, as for every candidate.

**Offline checker** (`fora/relaxation.py`, standard library): `normalize(model, relaxed, requirements=)`,
`prices_of`, `dual(norm, prices)` (exact; `Dual.bound(norm)` in the original sense), `optimum(norm)`, `feasible`,
`check(model, relaxed, prices=, feasible_point=, claimed=, optimum_value=, orientation=)` -> {status valid / refuted /
unchecked, duals, claims, violations, why}, `price_loop(norm, oracle=, prices=, step0=, max_step=, iterations=, seconds=,
clock=, stagnation=, verified=)` (the reference projected subgradient: bounded scaled step, gap-based only with a
verified objective and a valid bound, stops on time, iterations, stagnation, zero residual, an empty X or a numeric
error, keeping the best valid bound; an inexact oracle iteration is guidance only). Enumeration is capped
(`MAX_BLOCK_POINTS`, `MAX_POINTS`): beyond it a check is `unchecked`, never valid.

**First experiment** (unsplittable multicommodity flow; test assets only): `tests/fixtures/problems/toyumcf` (two tiny
instances in Barnhart's instance schema, its own checker), `tests/fixtures/relaxation/umcf_model.py` (the declared
node-arc relaxation with `claimed_bound` and a restricted-pool `pool_bound`) and `umcf_lagrangian.py` (a hand-written
reference arc-pricing solver: price loop, pool, capacity restoration by pool paths, rerouting, rejection and a
restricted master; only validated answers kept). `tests/relaxation_compare.py` runs it and, given `--existing`, another
solver's bytes (read-only) under `fora.engine.evaluate` on the fixture and, with `--public`, a problem's public instances,
writing only `<out>/comparison.json`.

## Hybrid: price-guided ALNS (implementation plan task 13; `fora/hybrid.py`, `fora/ablation.py`, `[strategy] hybrid`)

Combine methods only after testing each one. A hybrid solver is an ALNS solver (the contract and layout above) into
which A2 integrates the prices of an APPROVED A4 decomposition proposal (the version variant R integrates: C4-reviewed,
every unproved claim removed; the prices are guidance only). The framework still writes no solver code: `fora.hybrid`
holds prompt contracts, the layout check is `alns.layout(code, priced=True)`, and the rest is job configuration and
evaluation. The **hybrid variant** is a method whose plan selects `hybrid` while `[strategy] hybrid` (which needs alns
and relaxation) is on. With `hybrid` off nothing below happens.

| Who | What |
|---|---|
| A2 build (`a2_programmer._strategy`) | `alns.A2_CONTRACT`, then `hybrid.A2_BUILD`: the method is built as the UNPRICED ALNS first, the independently tested search the hybrid falls back to; no price is invented before A4's proposal is approved; the ALNS layout gaps apply (pricing optional) |
| A3 (`a3.build_job`) | a hybrid search follows the ALNS contract (`alns.applies`: reward rules, diagnostics, layout rejection); a parent that carries a pricing section also gets `hybrid.A3_PRICING` in every level (the priced operators, `share` and `refresh` evolve; the section, the unpriced operators and the fallback stay), and the evaluator rejects a child that drops the section (`alns.rejected`) |
| A4 (`a4.decomposition_applicable`, `a4.DECOMPOSITION_VARIANTS`) | a hybrid selection opens the same decomposition path as `decomposition` (proposal, tiny-case checks, C4, removal of unproved claims); the proposal prompt ends with `hybrid.A4_NOTE` |
| A2 combine (`a2.integrate_hybrid`, role `a2:hybrid`, charged to A2; `a2_prompts.hybrid_messages`) | the tested unpriced ALNS body plus the approved proposal under `relaxation.A2_RULES`, `hybrid.INTEGRATION` and the ALNS contract (`hybrid.TASK`): the prices identify contested resources (priced coupling constraints weighted by use); priced removal operators free the decisions contributing most to them, the existing repairs rebuild the neighbourhood and the complete validator and the recomputed ORIGINAL objective decide what is kept; priced and unpriced operators are mixed (the priced ones take at most `share` < 1 of the choice); prices are refreshed every `refresh.every` moves only with `refresh.min_left` of the search window and twice the last pricing pass left; a pricing failure (exception, non-finite value) switches pricing off and the unpriced search continues with the saved answer. The priced layout is part of the contract (`alns.gaps(priced=True)`, repaired like other gaps). Candidate: origin `A2+A4`, parent = the ALNS body, `metrics["decomposition"]` exactly as R's (so C3's binding to the proposal, `decomposition_blockers` and `paired.decomposition_reasons` apply unchanged), `metrics["hybrid"]` (`hybrid.record`: ALNS body, proposal digest and version, pricing section, the unpriced override), `metrics["strategy"]` variant `hybrid` |
| A5 C3 (`a5.review_candidate`) | a candidate with `metrics["hybrid"]` also gets `hybrid.c3_section` (`C3_CHECK`: mixing and the cap, refresh only with time left, fallback with the saved answer kept, no price as a hard constraint or in a kept answer's objective, full validation) beside the decomposition's C3 section |
| diagnostics | the hybrid's `ALNS_STATS["pricing"]` travels in the development tail; `alns.collect`/`summarize`/`artifact`/`development_row` report the priced operators' use apart |

**Five-variant ablation** (`fora.ablation`): `five_variants(parent, alns_body=, relaxation=, hybrid=)` -> (variants,
{name: why missing}) and `five(variants, cases, *, slug, python, checker, direction, seeds=(), retries=1, workers=1,
keep=None, margin=0.0, missing=None, evaluate=engine.evaluate)`. Variants: `parent` (unchanged), `fixed` (the tested
unpriced ALNS body, `{"adaptive": False}` and pricing off), `alns` (the same, adaptive), `relaxation` (R), `hybrid` (HR);
without a separate ALNS body the hybrid's own body with pricing off stands in (labelled `from`). `development_only`
refuses validation, adversarial-validation and sealed stress cases and any case of a scored A5 suite (`suite_id`).
Result: `compare()`'s (rows, summary with the objective `distribution` per case, wall time, first feasible time,
feasibility rate, memory, output size, operator use with `pricing`; paired against the parent with `worst_case`) plus
`contributions` (`QUESTIONS`: `moves` fixed vs parent, `adaptation` alns vs fixed, `pricing` relaxation vs parent,
`combination` hybrid vs the stronger of alns and relaxation; each with its own matched pairs and a `verdict`: helps,
hurts, no measurable difference, unmeasured, unavailable), `gaps` (to an independently proven optimum where a case has
one; to a solver-reported bound only for a variant flagged `bound_verified`, i.e. proved claims, else "guidance only"),
`unavailable`, `questions`. `digest(result)` and `frozen(result, nominee, file=, time=)` freeze a line's ablation and its
nominee before independent validation.

**Development comparison** (a paired line's `_Run.nominate`, enabled runs with `[strategy] hybrid` only):

1. B, H.., C, HC and R are measured as before (`measure`).
2. HR (`_Run.hybrid_variant`, line variant `hybrid` only): built only after its parts were tested HERE: R was measured,
   and the unpriced ALNS body (A3's best with a valid ALNS layout, else B) passed every development gate
   (`_tested_alns`); A2 combines that body with the line's ADMITTED proposal version (read from its
   `research/<line>/decomposition-<n>.json`). Otherwise HR is skipped with the reason. HR is then measured like every
   variant (gates, `decomposition_blockers`).
3. The ablation (`_Run.development_ablation`, line variant alns, decomposition or hybrid): `ablation.five` on the line's
   development cases (public, TRAIN, tiny, regression; never the sealed set, a validation or adversarial case or a
   scored suite) with the seed schedule `strategy.seed_schedule` (round 0 unseeded, then `seed .. seed+repeats-1`),
   each case's limit and the engine's caps; B is the parent, the tested ALNS body gives `fixed` and `alns`, R
   `relaxation`, HR `hybrid` (missing ones are listed under `unavailable`). Saved as `development/<line>/ablation.json`
   (with `candidates`: variant -> line variant, candidate, SHA-256); the line records `ablation` (file, digest, seeds,
   cases, cost, the variants, each contribution's verdict). It refuses to run in finalize (`run.paired_final`).
4. Selection on development evidence (`_Run.ablation_blockers`): HR is blocked unless the ablation's `combination`
   verdict is "helps" (it beats the stronger of ALNS and relaxation on matched seeds); no ablation (skipped for time)
   blocks HR too. Each measured row shows the contributions that concern it (`ablation`).
5. Freeze (`_Run.freeze_ablation`): `line.ablation.frozen` = `ablation.frozen(...)` (file, digest, the nominee's variant
   and full SHA-256); the nominee entry carries `ablation` {file, sha256}. Finalize never runs an ablation; the common
   comparison measures the frozen bytes. An HR nominee passes finalize's `paired.decomposition_reasons` exactly as R.

HR and the ablation exist only in a paired line's development comparison; a standalone run with a hybrid plan gets
the hybrid's A2, A3, A4 and A5 texts and variant R (its comparison runs scored validation cases, where no ablation may
run), but neither HR nor an ablation.

**Budget**: `_Run.nominate_reserve(..., hybrid=, tag=)` adds HR as a variant (`_Run.combinable(parent)`, like
`decomposable`) and the line's ablation only when the launch plan reserved it (`ablation_plan`, `ablation_reserve`:
rounds x variants x one development stage). The launch plan (`track_lines.work_plan(hybrid=, ablation=)`, from
`paired.track_work` when `[strategy] hybrid` is on: rounds = 1 + repeats, 5 variants) reserves HR and, at the `full`
level, each line's ablation; the `no-ablation` level (`track_lines.levels_for(lines, ablation=True)`) drops the
ablation before any variant is reduced. Unreserved, the ablation runs only when the nominee reviews still fit after it
(`need(cost + reviews)`), else it is recorded as skipped. With `hybrid` off: no HR, no ablation, the plan and every
reserve unchanged (`DisabledModeTest`).

**Test assets**: `tests/fixtures/hybrid/umcf_hybrid.py` (a hand-written price-guided ALNS on `toyumcf`: valid priced
layout, safe, safe boundaries, standard library only), `umcf_greedy.py` (the parent's construction), and
`instances/contested_instance.json` (two contested arcs; enumerated optimum 45, greedy 94); `tests/test_hybrid.py`.

## Feasibility failures and repair (improvements 6 and 14)

- **Failure classes** (`fora.feasibility.classify`): `empty` (empty or near-empty decisions, fewer than 5% of
  a known solution's decision entries, rejected by the checker or far below a known feasible solution) is
  reported apart from `infeasible` (a non-empty answer the checker rejects); then the engine's no-answer
  statuses (crash, timeout, memory, no_output, invalid_json, too_large) and `gap` (feasible, quality only).
  Every class but `gap` is a **feasibility failure**: it scores 0 on a feasible instance.
- **Feasibility gate**: with `[data] gate > 0`, A6 builds TRAIN and VALIDATION during the baseline phase; up to
  `gate` witnessed TRAIN cases with every optional feature active run after the first public case at every A2
  build and repair. A feasibility failure there is A2's own defect with a witness (the case), repaired like a
  crash within `[budget] repairs`; the same cases run at C1 and C2.
- **Scale ladder** (reviewer item P1-b, plan task 3; `a6.scale_targets`, `a6.scale_cases`, `_Run.scale_train`,
  `[data] scale`, `scale_regression`, `scale_gate`, `scale_draws`, `scale_minutes`, `scale_revise`, `scale_tolerance`,
  `scale_extreme`): in the same baseline step, before A2's first build, A6's saved training generator adds TRAIN cases
  `scale-k<i>-<seed>` matching the STRUCTURE of failures: the `medium` and `large` tiers of its size axis (levels 0.5
  and 1; level 1 is its SIZE_MAX, the statement's largest realistic instance), an optional `extreme` level beyond it,
  and `near-failure` tiers (legacy records: `regression`) whose targets are the DIMENSIONS of the registry's
  regression cases of the key (`instances.shape`: the length of every top-level collection and the common length of
  every uniform nested one, by path, e.g. `routes[]`, `arrivals[].counts[]`; restricted to the public paths and to the
  independent ones A6's analysis names; the most distant from the public instances and the median). Bytes and the byte
  ratio are recorded as diagnostics only and NEVER become a size multiplier. Each near-failure tier is planned from
  bounded probes of the generator (multiples 1, 2, 4, ...; no probe predicted, with an allowance for accelerating
  growth, past `a6.PROBE_BYTES`, a quarter of the answer limit or `PROBE_SECONDS`): its growth per dimension
  (`a6.growth`, local log-log exponents, flagged nonlinear or accelerating) gives the multiple that best matches the
  shape (`a6.plan_shape`); the draw asks for `knobs["dimensions"]` when the generator declares those paths in
  `DIMENSIONS`, and is redrawn with adjusted dimensions and new seeds within `scale_draws` and `scale_minutes` until
  every dimension is within `scale_tolerance` (`a6.shape_status`). A shape the size knob cannot reach is labelled
  MISSING without drawing the overshoot, and a missing tier gets one NEW DRAW from a generator A6 revises to honour
  `knobs["dimensions"]` (role `a6:scale`, `scale_revise` calls; it sees its generator, the probe table and the target
  dimensions, never a failure's content), written with its own `generator.py` under `cases/scale/` (its own TRAIN
  lineage). A small survivor never satisfies its tier: the closest valid draw is kept labelled `undersized`, an
  overshooting one `extreme`, and the tier stays a gap. Only dimensions are read from the regression cases. The cases
  are TRAIN of A6's lineage (records carry `tier`, `status`, `target`, `dims` and the generator version in
  `cases/train/records.json` or `cases/scale/records.json`; `cases/scale/tiers.json` and state.json `scale` hold per
  tier the target and achieved dimensions, seed, generator version, status, rejection reasons, probes, growth, ranges
  and gaps; checked disjoint, registered in the suite store), so validation and final suites stay independent. The
  gate takes `scale_gate` (default 1) witnessed scale cases by structure: an achieved near-failure shape first, then
  large, extreme and medium, closest to its target (`_Run.choose_gate`); A2's gate prompt lists every gate case's size.
- **Generation diagnostics and resources** (plan task 3; `fora.instances`, `fora.engine`): every generated case
  records its dimensions, instance and witness bytes, the generator version (store prefix and full SHA-256) and the
  generator's own memory; a dropped draw keeps its reason, seed, knobs, dimensions, bytes, witness bytes and digest and
  checker cost in `rejected/records.json` (`instances.rejections`). The generator, the solver and the checker are
  monitored separately: the checker runs under `fora/infra_checkrun.py` with its own limit (`engine.CHECKER_MEMORY_MB`)
  and reports `RunResult.checker_seconds`/`checker_mb`; a checker stopped for memory gives no verdict (CHECKER_ERROR, a
  defective test, never the solver's failure). A reading that could not be taken is unknown (`None`; a cap `ps` could
  not watch is `monitored: False`), never 0. A witness check is stopped at its allowance, and one above
  `instances.RECHECK_SHARE` of it or of unknown memory runs twice: the higher reading counts and differing verdicts drop
  the case as a defective test.
- **Blocking regression cases** (`[data.adversary] block`, default `"feasibility"`): an A6 defeat with a
  planted witness whose failure is a feasibility failure becomes a regression case. A candidate with a
  feasibility failure on any known-feasible regression case (A6 defeats, A5's reproduced witnesses with an
  enumerated outcome, disclosed witnessed stress cases) is never frozen, promoted or released
  (one definition, `fora.selection.feasibility_failures`: C1/C2 decisions, the hard gate of every selection and
  release head-to-head `fora.selection.gates(direction=)`, and the C5 gate). Quality-only (`gap`) defeats
  stay non-blocking evidence (`"all"` makes them regression cases that block only on a feasibility failure;
  `"none"` restores the evidence-only behaviour).
- **Failure-driven repair** (`_Run.repair_failures`, improve phase): when the incumbent fails a blocking case,
  the owner is found by ablation (A4: the failure disappears without its module; A3: the frozen baseline passes;
  else A1/A2 as A5's C2 review attributes) and the C1/C2 loop runs in repair mode (same_failure_limit, back to
  the model, then `[budget] repair_switches` other methods). A repaired candidate reruns every regression case
  and becomes baseline and incumbent only after C2 and C5. Attempts are recorded in `state.json` `repairs`.
- **Feasibility-repair line** (reviewer item P1-a; `_Run.feasibility_trigger`, `feasibility_seed`, `feasibility_line`,
  `a2.repair_feasibility`, `[repair] feasibility`, `defeated_by`, `attempts`, `lines`). Trigger rule: the problem has no
  eligible incumbent in the registry (a paired track whose pinned incumbent is CURRENTLY eligible: never; plan task 2:
  a pin suspended since launch no longer suppresses it, `_Run.pin_eligible`) and one known-feasible blocking
  regression case of the kit was failed by at least `defeated_by` (2) DISTINCT solver hashes, counted per input
  (SHA-256 of its bytes): the registry rows' `failed_by`, the active fallback designation's unresolved blocking
  failures and the failure history (this and earlier runs). Where: before the first build of the baseline phase (the
  line is the primary path instead of fresh method cycling), inside `develop` when the same failure repeats on
  blocking cases (instead of the fresh rebuild and the method switch: the method is left for the line) and after each
  method. Seed (plan task 2): the strongest COMPATIBLE implementation, this run's newest runnable candidates (at most
  `[fallback] contenders`) and the registry's parents (`_Run.seed_records`: the fallback designation, the eligible
  records, then failed and suspended versions and archives by fewer recorded failures; at most `[repair] seed_records`
  (4)), each recoverable (`_Run.registry_parent`: its `parent/candidate.json` only when it reproduces the recorded bytes
  with one of engine.LOADERS, else `fora.wrappers.recognize`) and allowed (inside a track only when its recorded
  authorship is known and of the track's author family, `seed_permission`; never a record of the open sibling track),
  measured as its EXACT recorded bytes (`_Run.exact`, state.json `exact_bytes`) on the line's cases (every public case,
  the tiny cases, every known-feasible regression case and the gate; never a sealed case) and ranked by
  `_Run.seed_rank` (public and tiny cases, distinct confirmed blockers, remaining failures, then quality; never
  fora.fallback's ranking); deduplicated by bytes and editable
  source; a seed an earlier line started from or ended with is not used again. Every exclusion is kept with its reason
  (`seed.excluded`; with no seed, state.json `feasibility_seed_searches` and the event, and method development goes
  on). A suspended seed stays suspended; a repair is a NEW candidate. The line (plan task 4): up to `attempts` A2
  feasibility repairs (role `a2:feasibility`: the failing cases with size, structure, the run's termination, elapsed
  time, memory, output bytes, time to the first validated answer and the checker's message, the constraint requirement
  ids, the line's earlier repairs, the ablation's attribution (`line_attribution`: A4 module, evolved code,
  construction, or formulation and validation), the failure history; "the only goal") of the line's best so far. Each
  attempt is measured per input (`line_outcomes`: pass, fail, unknown); unknown rows (a missing row, a checker error, a
  host interruption) are measured again up to `[repair] retries` (2) times first (`line_measure`); a repair replaces
  the best only when no line case is still unknown (else it is "unresolved", routed to the evaluator: event `evaluator`,
  the line's `infrastructure`; the last measured parent stays), it breaks no public or tiny case that passed, and it
  has fewer public/tiny failures, then fewer DISTINCT confirmed blockers (per input content), then fewer remaining
  failures (`line_compare`, `line_rank`). Every attempt keeps its per-input outcomes, what it fixed and broke, its
  failure details and why it was (not) kept; the attempt that fixed most without being kept is `partial`. An answer
  with empty decisions on a known-feasible case whose witness decides something is a failure whatever a checker says
  (`feasibility.classify`, a silent empty sentinel). No A5 call until the best passes every line case, then
  `develop(start=best)` runs the normal C2 (A5's review, stress cases), freeze and release. Recorded in
  state.json `feasibility_lines` (trigger, seed and its ranking, attempts, outcome `frozen`, `not verified at C2` or
  `unresolved`) and the failure history (`line<n>-seed`, `line<n>-<k>`). An unresolved line leaves method development
  to continue (with the history). At most `lines` (2) per run.
- **Failure history** (reviewer item P1-c; `fora/lessons.py`, `_Run.learn`): every candidate evaluated at C1, C2,
  the feasibility-repair line or a failure-driven repair check adds one entry to `<run>/failure-history.json`: run,
  registry key id, stage and label, candidate id and the SHA-256 of its composed bytes, method, how it was made
  (`build`, `rebuild` (a fresh build from the reviewed model), `repair`, `revision`, `construction`, `feasibility
  repair`), parent, formulation version, and its visible failing cases (name, kind, failure class, `blocking` (a
  known-feasible regression case), the checker's first line, the input's SHA-256 prefix and size, seconds and limit)
  with what was tried (A2's notes, the review's hypotheses). Only shareable names are recorded (never a sealed stress,
  validation or final case). At its first phase a run copies the entries of the newest `[repair] history_runs` earlier
  runs of the same problem and key into the file's `earlier` list (a paired run's track never reads its sibling
  tracks), and at every phase start the registry's disclosed `failed_by` diagnostics of hashes without a history
  of their own (archived and legacy solvers) into its `registry` list (`_Run.registry_history`, plan task 2;
  never what the open sibling track recorded).
  `lessons.section(run, "a2"|"a1")` renders a bounded summary (`lessons.CHARS`): the blocking cases that keep
  failing (distinct solvers, methods, classes, the checker's message), then the newest attempts; it is part of every
  A2 build, repair, construction, migration and feasibility-repair prompt and of A1's revision prompt. A5 never gets it.
- **Evidence reuse** (reviewer item P2, plan task 7; `fora/evidence.py`, `[repair] reuse_evidence`, `reuse_reviews`):
  a case result is reused only when everything its judged outcome depends on is identical. The key (`EVIDENCE_VERSION`
  2) is the SHA-256 of its `material`: the composed solver's bytes, the seed the run passes, the input's raw bytes
  (read at use; the case's name does not matter), the time limit, the published checker's bytes, the environment
  (`evidence.environment`: interpreter path and resolved binary with size and time, `pyvenv.cfg`, the nearest
  `requirements.lock`, the installed distributions, operating system and machine) and the canonical run settings
  (`evidence.run_settings`: problem name, concurrent case runs, the sandbox's memory, open files and answer limit, the
  solver process's environment variables, the checker's runner, timeout and memory, the message's violation lines,
  the host-sleep rule, the bytes of `fora/engine.py` and `fora/infra_checkrun.py`). Never across different solver
  bytes. The store is `runs/<slug>/_evidence/<key[:2]>/<key>.json`, shared by the problem's runs, a paired run's
  tracks and its final step; a record holds `version`, `key`, `material`, `detail` (the environment and settings
  themselves), `case`, `row`, `origin`, `stored`, optionally `supersedes`, and `seal` (SHA-256 of the rest);
  version-1 records are never read. Only measured outcomes are stored: `ok`, `infeasible`, `invalid_json` and
  `too_large` (judged on the output file: the row must carry its `output_bytes` and `output_sha256` and the kept copy
  must match them), `crash` and `no_output`; a timeout, a memory kill, a host sleep or a checker error is measured
  again, and so is a result whose input, checker, environment or settings changed while it ran. A stored result is
  adopted only after verification (`Store.lookup`): seal, version, key and every material field, a reusable outcome,
  and the kept output's length and SHA-256 against the judged output (again on the copy into the new run). Missing,
  corrupt, changed or unverifiable evidence is a miss with its reason: the case runs again and the fresh result
  replaces the record, which is kept as `<key>.stale-<n>.json` and named in `supersedes` with its original origin;
  a record that verifies is never overwritten. `_Run.evaluate(..., reuse=True)` is used at C1, C2, the repair check
  and its ablations, the feasibility-repair line and the guaranteed chain's constructions, and the fallback ranking's
  measurements reuse too; C5, comparisons and their variability repeats, screens, timing references and approvals
  never do. Every reused row is listed in the saved report (`"reused": {case: {"from": {run, candidate, label,
  report, time}, "key", "output_sha256"}}`, `from` always the run that measured it; the fallback ranking writes
  `fallback/<name>/<label>/reused.json`), each adoption is appended to `<key>.trail.jsonl`, its kept output and log
  are copied into the new folder, and state.json `evidence_reused` counts them (`evidence_refreshed`: results that did
  not verify and ran again, with why). A5's previous REVISE at C1/C2 (same develop loop) is reused instead of a new A5
  call only when nothing A5 was given has changed (plan task 7, `_Run.reuse_review`): A5's OWN decision was REVISE
  (never an approval, nor a PASS or HOLD the blocking check overruled), and the diagnostic context
  (`_Run.review_context`) is identical: the checkpoint, the reviewed formulation's digest, the method assumptions
  (its formulation entry, the candidate's method, MIP flags and origin), every case's digests in order
  (`required.frozen`: raw input and witness bytes, expectation, checker version, limit), every row's complete
  diagnostics (`failure_diagnostics`: status, failure class, the COMPLETE checker message, exit code, signal), every
  output's SHA-256 and A5's kit. A finding owned by a code author (A2, A3, A4) depends on the source: changed bytes
  get a fresh review. The coarse `_Run.signature` (digits normalised, first 48 characters) only counts repeated
  failures (`same_failure_limit`). The reused review is written as its own `reviews/C<k>-<n>.json` (with
  `"reused"`) and binding (`reused_from`: the record A5 itself wrote, also through a chain of reuses; `reused`:
  `from`, `via`, `subject`, `context` (SHA-256), `same_bytes`, `why`; the candidate's SHA-256), only ever as a
  REVISE, and A2's feedback says its change left every failure as it was.
- **Failure details** (issues 04, 19, 20; `fora/failures.py`): every engine run records the solver's termination
  apart from the published checker's outcome: `RunResult.exit_code`, `signal`, `seconds`/`limit`, `peak_mb`,
  `slept` (host sleep: never a failure), `output_bytes` and `output_sha256` of the exact solution file (kept under
  the run folder when `keep` is given: `<keep>/<case>.json` and `.log`), and `first_feasible_s` (solver-reported).
  `failures.detail(row, case)` is the record (`solver.outcome` exited/crash/timeout/memory/host_slept,
  `output` path/bytes/sha256/over_limit against 16 MiB, `checker.outcome` feasible/infeasible/error/not_run with the
  message, its first line and the checker version). A checker `error` (the published checker timed out, was killed,
  is unavailable or wrote no usable result) is missing evidence: `RunResult.measured` is False, so every recheck,
  replay and post-release check lists the case as unmeasured (hold or retry), never as failed, and nothing suspends a
  hash on it; a non-zero checker exit stays a rejection. Pin qualification (`pinned/qualification/`), `release.recheck`
  and `release.replay` (`keep=`; `details` per failed or unmeasured case), C1/C2, the repair loop and every
  comparison (`coordinator.evaluate`, `solutions/<candidate>/<label>/` and the saved report) keep it. A2's repair
  and construction prompts (`a2_prompts.report_text`) and A1's revision prompt (`a1_prompts.failure_evidence`, from
  the review's visible rows) show one compact line per failing visible case: the termination, elapsed/limit, peak
  memory, input and output sizes, the checker's first line and the requirement ids the review's findings tie to
  it. Hidden suites never appear. Diagnostic (read-only on the registry): `python -m fora.failures replay SLUG
  [--hash H ...] --out DIR` replays exact recorded bytes (default: the key's suspended hashes, the incumbent and the
  designated fallback) natively on the public cases and the registry's regression suite, at most `--workers` (2)
  cases at once, and writes reports, kept outputs, `details.json` and `summary.json` under DIR only.

## Always a solver (the user's decision 3; `fora/fallback.py`)

No problem ever ends unresolved and every requested problem is in every submission package. The chain: (1) the
registry's eligible incumbent or a published winner; (2) nothing eligible: a rechecked rollback to an earlier
eligible release, else the best AVAILABLE solver ranked by `fallback.rank`: passes every public case natively and in
Docker, then fewest blocking feasibility failures, then Q on the validation suites, designated with
`registry.set_fallback(tier="fallback")` and its unresolved failures; (3) while none passes the public cases the
coordinator keeps working until its deadline within `[fallback] reserve_minutes`: `a2.construct` (the simplest
constraint-respecting feasible construction from the reviewed formulation, feasibility-first contract), repaired with
the failing cases; (4) last resort: the best candidate anyway, tier `last-resort`. Suspended hashes take part in the
fallback tier only. A designation saves the LINEAGE of its solver (plan task 2; `fora.lineage`, `_Run.designation_lineage`): the run folder
that generated the candidate (a paired run's track, never the finalize or cross step that designates it; info `run`,
`track`, `phase`, `designated_in`), the generating phase's code revision (info `provenance` generating_*: never a
review status), the parent, the models that actually answered its author roles (the hash-bound review bindings,
checked against the run's author calls; a mismatched binding establishes nothing; info `authorship`) and those
hash-bound review records (copied into the record with their own verdicts); an existing record gets it as `lineage`
and `authorship` attachments. `python -m fora.lineage backfill [SLUG ...] [--apply]` (a dry run unless --apply,
idempotent, attachments only) does the same for records designated before. An authorship record never upgrades a
verdict and never changes eligibility, a suspension or the token. Every solver a designation compares is measured under identical conditions (the same public,
regression and validation cases, limits, retries and Docker replay of the leaders; `_Run.fallback_evidence` /
`fallback_measure` / `fallback_ranking`): rows measured in different places are never mixed, so a decision's own
ranking stands in only when it matches the pool (`_Run.reusable`: every member, the same bytes, one recorded
measurement, i.e. one `evidence_signature` of cases, limits, seeds, retries and protocol, complete evidence, and a
measurement that ran every known-feasible regression case the registry holds now: `_Run.unmeasured_regressions`, so a
case another worktree added after the comparison means measuring the pool again), and a track's constructions run on
the very cases its pool ran (`_Run.rescue`; bytes already ranked under another name are an alias of that row, never a
second row: one ranked row per SHA-256, `fallback_measure` "aliases"). Plan task 5 (matched evidence): the pool is
deduplicated by full SHA-256 and every hash considered is accounted for (`coordinator.PoolLedger`: included, a
duplicate alias, or excluded with the reason, such as the predeclared `[fallback] contenders` limit); a measurement
still missing after the retries is disclosed on its row (`incomplete`, `required_unmeasured`, `unknown`) and never
counted as a failure, but ranks as not shown to pass: at the same count of required cases not shown to pass the
complete row wins, so a solver never benefits from dropping its worst observation; Q is compared only between rows
with the identical, complete and sufficiently populated scored set (else `quality_withheld`, Q None); the final tie
break is the full SHA-256. A designation keeps its ranked row (`rank`, `fallback.RANK_FIELDS`) and its per-case
evidence (`evidence`, `fallback.designation_record`: native public results, Docker status and note, every required
input's canonical hash and outcome, sealed cases as counts, blockers, unknowns, quality, the pool's accounting) in
`fallback.json` and the record's `fallback` attachment; `fallback.record_row` reconciles it with the C5 record and
the failure records (an evidence case lands on a regression row by its canonical input only; by name only when it
names no input), so a reread reproduces the designation's public status, distinct blockers and unknowns; a record
counts every public case of its problem nothing measured for it as not shown to pass (`fallback.public_names`). A
designation the registry refuses (a `Conflict`: it moved since the ranking started) is reported as not designated:
state `fallback` `designated` false with `not_designated`, status `held`, and paired.json / cross.json
`decision.fallback` `designated` false. A
non-competing suspended reference (paired finalize 5b) needs the same completeness (`selection.matched_sets`):
otherwise `insufficient evidence` with the missing cases or the skipped reason, and no quality warning. `selection.head_to_head` returns outcome `fallback` (with its `fallback` ranking) instead
of `unresolved` whenever a contender ran; `state.json` `status` is never `unresolved`. `fora.submission.build` gives
every requested problem an entry (incumbent, else designation, else `fallback.rank_records`) and flags every
non-incumbent entry; it refuses only changed, stale or tampered bytes, a problem with no recorded bytes at all, and
required regression evidence that is neither verified against its seal nor genuinely empty. An entry whose
publication or designation `why` carries a `quality_regression` note (a paired run adopted it in place of a
suspended incumbent that scores better on ordinary validation, `fora.paired` finalize 5b) is never refused: its row
gets `quality_regression`, the manifest `quality_regressions` lists it and the build prints a `!!!` line. The manifest
counts its entries apart (task 6, `counts`: `incumbent`, `fallback`, `last-resort`, `other`, `chosen_by_builder`;
`submission.tiers`), the build prints them, and `verify` fails counts that disagree with the rows. A suspended fallback
is never described as eligible (status `fallback`/`last-resort`, flag `SUSPENDED (not eligible)`).
`fora.submission.verify` (issues 22 and 24) passes only a package with exactly one row and one staged solver per
requested problem, matching its registered entries and its snapshot, whose registry state (key, generation,
incumbent, fallback designation (task 6: by `registry.designation_digest`, a digest over the designation's WHOLE content:
tier, evidence, unresolved cases, warnings and any field it gains; the same hash redesignated with another warning is
stale), required regression digest) has not moved since and whose required regression
evidence is still verified or empty (a removed, truncated or corrupt index, or a lost seal, fails it); malformed data
fails, never raises.

Amendment section 1: the release contest and a paired run's common comparison add every ELIGIBLE historical version
of the registry and every QUALIFIED archived candidate, each exactly once (`registry.contenders(settings, key,
exclude=)`: eligible non-incumbent hashes, then qualified candidates whose qualification saw the current regression
suite; never a suspended hash or one with a recorded failure; `info["status"]` is `eligible` or `qualified`), on the
same fresh frozen suites under the same rule; a winning one goes through the same C5 as any winner
(`coordinator.historical_release`: its exact bytes on all public cases, the required regressions and a fresh bound
final suite, natively and in Docker) and is re-published through the registry against the comparison's token; a C5
failure keeps the eligible incumbent.

## Registry evidence API (`fora/registry.py`; stable for the release, C5, publication and comparison code)

| Call | Contract |
|---|---|
| `regression_suite(settings, key)` | `{"cases": [Case], "missing": [{"name", "why"}], "size": rows, "evidence": regression_evidence()}`: every readable regression case (kind `regression`, `expected` with the feasible solution's path and objective) and the rows whose input or feasible solution is missing, plus every problem of incomplete evidence (issue 07); hold when `missing` is not empty and the cases are required. `regression_cases` returns the readable cases only |
| `regression_evidence(settings, key)` | issue 07: `{"state", "ok", "count", "index", "sealed", "digest", "problems", "unsealed"}` from the index and its seal (`regression-seal.json`, beside `regression/`); `ok` only for `verified` or `empty` (or `needs-backfill` with `[registry] unsealed_regressions = "accept"`); `view()["regression"]` is the required count, never 0 for a damaged index |
| `fora.required.build(problem, settings, kits, reserved=, base=)` | the ONE required regression list `(tuple[Case], record)` (also `coordinator.required_regressions`): kits then the registry, by canonical content, unique ids, `base` keeps an earlier list's ids; record `problems` non-empty means hold. One input under several names keeps every source, the strongest expectation (known feasible, with a witness) and the STRICTER limit; a source that demands a stricter limit than a frozen `base` entry, sources that disagree on whether an input is feasible (held for investigation), and a `base` whose record is lost or does not match its cases (never read as an empty list; an explicitly verified empty list has `count` 0 and `cases` []) are problems. Record version 2 (task 6) FREEZES per entry `input` (raw SHA-256 of the input bytes), `witness` (of the expected result's bytes), `feasible`, `witness_objective`, `checker` and `time_limit`, and `seal` (their digest); `base` cases are rehashed against what they froze (`required.drift`) and a changed input, witness, expectation, checker or limit, or an unavailable witness, is a problem. A version-1 record (no `version`) is checked by canonical content only |
| `fora.required.verify(cases, record, ran=)` | task 6: rehash at EXECUTION: `cases` are exactly the record's entries (same ids, one each), unchanged since frozen, the record matches its own `seal`, and every id has a result in the report `ran`; C5 (after its native run and Docker replay) and `release.recheck` (before and after its replay) hold on any problem, never suspend on it |
| `regression_rows(settings, key)` | the stored rows: `name`, `path`, `time_limit`, `expected`, `canonical` (one row per canonical input), `aliases`, `checker`, `verified` (the published checker's verdict on the feasible solution), `origin`, `failed_by` [{`sha256`, `case`, `why`, `time`}] |
| `failures(settings, key, sha)` | the recorded failures of exact bytes on the current suite; non-empty means never eligible. Each also names `canonical`, `checker` and `detail` (issue 21) |
| `failed_by` entries (issue 21) | `{"sha256", "case", "canonical", "checker", "why", "time", "actor"[, "detail"][, "source"]}`: a failure's identity is (sha256, checker version, canonical input), one entry per (sha256, checker) on a row (a legacy entry without a checker counts as the row's, else the key's). A witness dict may carry `"failure"` (`fora.failures.registry_note`), stored as `"detail"`. `fallback.record_row` returns `blocking_count` (distinct failures), `blocking`, `failures` [{name, canonical, checker, cases}], and apart, never counted: `suspended`, `defects`, `regression_measured`, `regression_unmeasured`; `rank_records` adds `matched_failures` |
| `add_regressions(settings, key, cases, failed_by=, why=)` / `suspend(..., witnesses=)` | add cases deduplicated by canonical input and record `failed_by`; new cases move the generation and invalidate every staged package carrying the problem |
| `contenders(settings, key, exclude=, awaiting=False)` | the historical versions a comparison adds (above); `awaiting=True` (reserve sizing only, `paired.declare_budget`) also counts archived candidates awaiting qualification, each once; a paired run admits only the batch its budget plan's rotation fits (issue 13, `deferred.json`) |
| `import_candidate`, `qualify(settings, key, sha, recheck=)`, `awaiting` | archived solvers awaiting qualification; `qualify` needs `release.recheck` of the exact bytes against the current suite and moves the generation; publish and add_eligible refuse an awaiting candidate |
| `release.recheck(..., extra=, required=, keep=)` | runs the public cases and `required` (a `fora.required.build` result, refreshed with its ids kept: `build(base=required)`, so a registry case added since is appended and every frozen case is rehashed), else a list built from `extra` and the registry by content; returns `regression_cases` (the registry rows it covered), `required` (count, digest, inputs_digest, seal, version), `inputs` (the input digests it ran) and `held` (incomplete evidence, or `required.verify` problems before or after the replay: ok False, nothing in `failed`); `rollback` and `qualify` require `regression_cases` naming every current case (a count-only recheck is refused), `inputs` covering every current row's canonical input when the suite is not empty (cases swapped at a constant count are refused) and complete evidence. `keep=` keeps the outputs and logs (the run folder) and `details` carries `fora.failures.detail` of every failed or unmeasured case (issue 21). `failures.witnesses(check, cases)` turns its failed cases into suspension witnesses (each with its `failure` note) |
| `release.rollback(settings, slug, problem=, recheck=, token=)` | issue 08: with `problem`, `token` is required: the registry token read BEFORE the recheck replay (advanced only by the caller's own changes); it is never read after the replay, so a concurrent publication, eligible solver or regression case makes the rollback fail (`NoTarget`) and the newer decision stays; no token: `Conflict` |
| `set_fallback(settings, key, sha, tier=, why=, ..., expected=, serial=)` | task 6 (issue 08): `expected` = the registry token the fallback ranking saw before measuring, `serial` = its `view()["fallback_serial"]`; `Conflict` when either moved and whenever an eligible incumbent exists (no designation beside one); the caller holds and records a new ranking as required, never retrying with a newer token. `fallback.designate(..., expected=, serial=)` passes them through |
| `authorship(settings, key, sha)` | `{"models", "families", "sources", "status"}` recorded at import; `status` `unknown` means a release review must hold |
| `publish(..., publication=)`, `publication(settings, key, sha)`, `publications(settings, key, sha)` | issue 17: every publication appends its own record `<record>/publications/<id>/` (`publication`: `{"info", "evidence", "reviews", "parent", "defects"}` of THIS publication; `release.publish` passes them); `publication()` is the one that authorized the bytes (named by their eligibility entry, else their latest `publish` event; `restored_by` after a rollback), never a later attempt (`status` `recorded`, written when known bytes are recorded again); the original record never changes |
| `authorizations(settings, key, sha)`, `authorization(settings, key, sha, kinds=, serial=)` | task 6: `<record>/authorizations/<id>.json`, append-only and read-only, one per SUCCESSFUL publication (same-byte reapprovals included), rechecked rollback, qualification and designation: `{"id", "version": 1, "kind", "status": "successful", "sha256", "key_id", "time", "generation", "token_before", "publication", "actor", "why", "generating": {phase, commit, dirty, run}, "authors", "models", "parent", "candidate", "comparison", "protocol", "native", "docker", "c5a", "review_status", "evidence": {name: sha256}}` plus `recheck` (rollback, qualification) or `designation` ({serial, digest, tier, unresolved}). `authorization()` is the latest successful one of `kinds` (`APPLICABLE["incumbent"]` = publication, rollback; `APPLICABLE["fallback"]` = designation of `serial`); before the log: the authorizing publication marked `legacy`. Manifest rows carry it as `authorization` (+ `packaging`) |
| `package_regression_digest(settings, key)` | issue 24: `{"count", "digest", "state", "evidence", "seal", "problems", "cases"}` of the required regression evidence a package relies on (canonical input, input and feasible-solution bytes, checker version per case); the digest is the issue-07 seal's formula over the index rows (with every row sealed it equals `regression-seal.json`'s digest); `state` is `held` (no count, no cases) unless the evidence is `verified` or genuinely `empty`, and a held key refuses a build and fails `submission.verify`; snapshots carry the digest and `regression_state`/`regression_evidence` (a snapshot without them predates the seal binding: refused), `stale()` and `submission.verify` compare it |
| `register_package(..., status="pending", designations=)`, `package_ready(settings, id, check=, manifest_sha256=)`, `invalidate_package` | issue 24: a package is registered pending before the builder's last freshness check and completed under the packages lock only when `check()` is empty and no invalidation marked it; `designations` (task 6): problem -> designation digest of each designated fallback entry, compared by `submission.verify` |
| `designation_digest(data)`, `fallback()["digest"]`, `view()["fallback_digest"]`, `view()["fallback_serial"]` | task 6: the canonical digest of the active designation's whole stored content (None without one). Snapshots carry `fallback_digest`/`fallback_serial` (in the snapshot digest; `stale()` compares it, so a snapshot without it is refused by the builder for a designated problem); a manifest row of a designated fallback carries `fallback.digest` and the whole `designation`; `set_fallback` invalidates every staged package of the problem |
| regression `Case.expected` | `feasible`, `witness` (the feasible solution's path), `witness_objective`, `checker` (the version that judged it); `Case.time_limit` the limit |
| `regression_tally(folder)`, `regression_counts(settings, slugs=None, problems=)` | implementation plan task 14, read-only: per problem key `{"problem", "key_id", "current" (the problem's current key; None without its data), "count" (the cases the key REQUIRES, never fewer than ever recorded), "index", "restored" (rows `restore_failures` wrote: expected `why` starting with `RESTORED`), "added" (every other row), "restored_names", "added_names", "evidence" (the issue-07 state), "sealed"}`. `paired.declare_budget` records the problem's current key in `budget.json` `"regressions"` at launch; `python -m fora.registry counts [SLUG ...] [--json]` prints every key. Never writes |

## Data separation (design section 7; amendment P0·3, dataset hygiene)

| Kind | Made by | Seen by | Promotion weight |
|---|---|---|---|
| `public` | portal | everyone, via the evaluator | 0% |
| `tiny` | A5 (with `expected`) | A5 designs; results shared as regression evidence | 0% |
| `train` | A6 (`fora.agents.a6_adversary`, role `a6`; `a6:scale` for a revised scale generator): its train set, optional holdout, the scale ladder (`scale-*`, P1-b and plan task 3, incl. `scale-r1-*` from the revised generator in `cases/scale/`), kept adversarial defeats and their twins (repair tests) | A3 and A4 searches; A2's feasibility gate | 0% |
| `validation` | A5's ordinary generator (role `a5:validation`, "sample, then construct"), frozen in the suite store | coordinator and A5 only (the comparison), never the searches or an author | 70% |
| `adversarial_validation` | A5's adversarial generator (role `a5:adversarial`, "several planted solutions and decoys"), frozen in the suite store | coordinator and A5 only | 30% |
| `stress` | A5's private generator: the C2 set, and a fresh final suite per C5 (suite kind `final`) | A5 and the coordinator's gates only; never prompts, never shared memory | 0% |
| `regression` | disclosed failures (after their decision), A5's reproduced witnesses, A6 feasibility defeats (`block-<name>`), the shared registry's regression suite of the key (merged into every development kit before C1, issue 18) | everyone | 0% |

The coordinator records every A6 case as `train`, whatever label it carries. Every `validation`,
`adversarial_validation` and final case carries `expected["witness_objective"]` (a witness the published checker
accepted, path in `expected["witness"]`) and `expected["suite_id"]` (its suite in `fora.suites`); the witness
objective is the case's common reference, fixed when the suite is frozen, before any contender runs. A suite
retires after one comparison (or a state.json `decisions` entry listing its id) and a final suite after its C5
decision; only then are its feasibility failures disclosed as `regression` cases, and the next comparison draws a
fresh suite. The suite store (`state/suites/<slug>/`) rejects any input seen before under another name, key order
or list order, in any role, run or track, and through the specification's shared exposure records
(`<registry>/<slug>/exposure/<spec id>/`, `fora.suites.Exposure`) in any other worktree; a generator that made
training cases (its version or normalized fingerprint) never makes scored or final cases (a fresh seed alone does
not establish independence). A final suite gets every check a validation suite gets, case by case against the
generator that made it (the stress generator; a typical case's own A5 ordinary generator): an empty or short final
suite holds C5. Shared records that cannot be read or trusted are exposure UNKNOWN, never empty: corrupt, missing,
emptied, rolled back or edited records, or a lost or corrupt seal (every write moves a serial on and updates a seal
beside the records and a mirror at `<registry>/<slug>/exposure-<spec id>.seal.json`: sha256 of the bytes, hash chain,
counts). The file is kept (a copy beside it) and never written until repaired, or reset (`Exposure.reset`, keeping
whatever the file still holds) and rebuilt (`import-history --rebuild`, `Store.reconcile`); no scored or final case
is certified unseen meanwhile (the comparison and C5 hold). A brand-new specification starts empty; records written
before the seal are sealed in place on first use. **No size cap**: a generated case is valid at any size (the size level
has no upper bound; a level above 1 asks for more than the generator's SIZE_MAX, which only calibrates the axis).
The checker-cost rule is a test-validity rule only: a case whose witness the published checker cannot judge within
its own limits (120 s, 4 GB; `[data] checker_share = 1.0`) cannot serve as a measurement and is dropped, never
shrunk or redrawn smaller; so is a case whose witness exceeds the 16 MB solution limit. Fixed references for the
other cases are the frozen baseline's objectives on each case (set at C2).
Only `validation` (70%) and `adversarial_validation` (30%) cases are scored, against their witness objectives
(`fora.selection.head_to_head`, amendment section 4); every other kind is a weight-0 feasibility gate.

## Run layout

```
runs/<slug>/<run id>/        state.json, calls.jsonl, literature/ (dossier), a1/, a2/, a5_private/, reviews/C<k>-<n>.json,
                             cases/, solutions/<candidate id>/, evolution/, research/, comparison.json,
                             release/ (solve.py, docker.json, release.json), failure-history.json (P1-c: this
                             run's entries and the earlier runs' copied at its first phase). A release approval's
                             reviews/C5A-<n>.binding.json also carries (plan task 8) "expected_parent" (the parent a
                             record other than the candidate file names, or null for a root), "protocol_digest" (the
                             authenticated protocol, null when it cannot be) and "reviewer_fallback" ([{"requested",
                             "answered"}]: another model answered the approval call); any of them failing makes its
                             review_status "unverified" (bindings without these fields keep their earlier reading).
                             A paired track's C5 result is {"passed": false, "deferred": true, "outcome": "deferred"}
runs/<slug>/<run id>/        a paired run (fora.paired): protocol.json (version 3, plan task 8: the whole effective
                             configuration, the seed blocks, the reference rule, the registry key and direction, the
                             model pair, the code; one canonical digest over all of it, config.protocol_digest; version 2
                             still authenticated), launch.json (read-only, written with protocol.json: {"version": 1,
                             "time", "problem", "protocol_digest", "protocol_version"}), pin.json and budget.json
                             (read-only; both repeat the digest beside "launch_version": 1; budget.json "protocol":
                             {"authenticated", "integrity"}, a protocol that fails authentication holds the budget,
                             "hold": {"why", "protocol": [...]}), pinned/ (the incumbent's
                             exact bytes, candidate and formulation), <track>/ (one coordinator run per track; reviews/AUDIT-<n>
                             is the audit of A5's tests), final/ (paired.json, the common comparison, C5 of the one winner;
                             under a budget hold, issue 13: the hold record, state.json budget_hold and the guaranteed chain;
                             paired.json "reference": the suspended pinned incumbent measured as a non-competing reference
                             ("comparison": "measured", or "unavailable" with "skipped": why; time_check reference
                             "seconds": its cost by paired.reference_cost, the same model that runs it),
                             "decision.reference" / "decision.quality_regression": the winner's V and Q against it;
                             "token": own, experiment (a verified track's suspension of the pin), foreign, regressions).
                             budget.json "calibration" (the reserve calibrated from the problem's measured finalize
                             steps: used or why not, sources with per-contender seconds, factor), "tracks_window_s" and
                             "admission_rule"; paired.json "timing" (version 1: key_id, limits, workers, docker,
                             measured contenders, case_runs, setup_s, comparison_s, after_s, c5_s; the next plans read it)
                             and time_check "admitted"/"admission" (deferred historical versions admitted from spare time).
                             budget.json "work" (fora.track_lines.WORK_RULE; [paired] plan_work): the level
                             (full, variants, incumbent, short, off), minimum_s, shared (prepare_s, audit_s, probes_s,
                             migration_s, build_s), lines.<line> (reserved, references_s, check_s, search_min_s,
                             variants, reserve_s, claim_s, why), reduced (every reduction with its reason),
                             variants_cap (the tracks' nomination reserve honours it), observed (sources) and levels
                             (each level tried: minimum_s, fits); "tracks.<track>.reserved_lines"; plan.work_level.
                             budget.json "tracks_deadline" is each track's authoritative limit ([run] deadline_at) in
                             every phase and on resume (a track's state.json clock "mode" "paired"; [budget]
                             compute_minutes never clips it); `fora.run --paired --run-id` resumes with the run's own
                             budget.json and pin.json, never re-declared.
                             Plan task 8, the frozen protocol carried through every step: the launch freezes
                             protocol.json and launch.json once (fora.paired.freeze_protocol; a resume never freezes
                             again); declare_budget (a queued problem), a resume (run_all), each track phase
                             (_Run.protocol_gate: track_sets passes run.protocol_digest; fora.coordinator.build_context
                             gives the worker the frozen configuration, config.FROZEN, with only its own keys
                             paired.WORKER_KEYS from its --set items), the budget-hold rescue and finalize all
                             authenticate it (fora.paired.authenticate: every launch reference agrees, the recomputed
                             digest matches; unknown keys are never rejected) before using it, or hold. A track's state
                             "protocol" {phase: {digest, held, why, integrity, differences}} (paired.json
                             tracks.<track>.protocol); finalize holds the nominees of a track whose phase held or ran
                             under another digest (paired.track_protocol). Legacy: only a run DEMONSTRABLY older than
                             freezing (no protocol.json, no launch.json, no digest, none of paired.MODERN_MARKERS in
                             budget.json, pin and budget made before paired.FREEZING_SINCE) finalizes under the current
                             settings ("legacy": true); a modern run with deleted files or stripped digests holds
<registry>/<slug>/<key id>/deferred.json   issue 13: the historical rotation (written under the key's lock, never an
                             eligibility change): {"version": 1, "problem", "key_id", "serial", "updated", "deferred":
                             [{"sha256", "reason", "run": "<slug>/<run id>", "time", "since", "serial", "first_serial"}],
                             "compared": {"<sha256>": {"run", "time", "serial"}}}; the launch plan reserves for at most
                             [paired] plan_historical (default 1) of them, the rotation's first; deferred hashes are
                             admitted at finalize from spare time in rotation order, else taken first next run;
                             only a hash the comparison actually measured is stamped "compared" (a comparison that
                             held before measuring it defers it with the reason), or one whose exact bytes a measured
                             contender carried (a duplicate, `same_as`). Plan task 9: before the plan, each historical
                             version gets ONE route (`fora.dispositions.route`: eligible, qualified, awaiting,
                             diagnostic-only, ineligible; budget.json plan "routes", "route_rule", "recovered");
                             missing authorship is first recovered from original evidence and attached ([paired]
                             recover_authors); diagnostic-only and ineligible versions never take a reserved slot and
                             are deferred with their reason; finalize admits diagnostic-only ones after every other
                             waiting version (`paired.admission_order`). A reproducibly repaired release candidate
                             (`registry.repaired_release`: the recomposition, passing `verify_recomposition`, of a
                             version the registry once released (`registry.released`) whose every recorded failure on
                             the current regression suite is class too_large) not yet compared gets a PREDECLARED slot
                             ([paired] plan_repaired, default 1; budget.json plan "repaired": hashes, slots, rule,
                             evidence), planned before the plan_historical slots and reduced after them, admitted
                             first at finalize; `paired.historical_plan` computes routes, held and priority
runs/<slug>/_evidence/       P2: reusable case results keyed on (solver bytes, seed, input bytes, limit, checker,
                             environment, run settings); <key>.json sealed, <key>.trail.jsonl, <key>.stale-<n>.json
algorithms/<slug>/solve.py   the released solver (composed source)
state/memory/*.jsonl         shared research memory; state/memory_private/ (A5); state/usage.jsonl (tokens: one
                             row per response received, rejected ones included)
state/literature/            literature HTTP cache, pacing files, reusable dossiers
```

## Process model

`fora.run` starts one `python -m fora.coordinator <slug> --phase ...` process per problem (concurrency from
`fora.toml`). The coordinator calls agent functions in-process (threads for the parallel steps). A3 and A4
each start their own `.venv-evolve` subprocess (`fora.evolve_worker`) with its own output folder,
population, seeds and checkpoints, and wait for it with a timeout from `ctx.budget.remaining_s()`.
