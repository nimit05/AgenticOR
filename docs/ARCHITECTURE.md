# Architecture as built

This maps every section, checkpoint and table of the design
([FrontierOR-Agent-Architecture.md](FrontierOR-Agent-Architecture.md)) to the code that implements it, and
lists where this build deliberately differs. The module contracts are in [../CONTRACTS.md](../CONTRACTS.md).

The design describes **two parallel tracks** (O and G) with **six agents** each. By default this build runs
**one track with six agents** (every role on the `[models]` lists); `python -m fora.run --tracks` runs the
**two cross-model tracks** of `fora.toml [tracks]` (Opus authors and Astra/Sol checks in `opus-author`, the
reverse in `gpt-author`) and then a cross-track verification that releases one finalist per problem (see
[Two-track mode](#two-track-mode-foratrackspy) and deviation 1). A6 is a separate role
(`fora/agents/a6_adversary.py`, its own models and call budget) that writes the TRAIN and VALIDATION
generators and challenges the incumbent; A5 keeps its own private generator for the sealed stress sets.

## Components

| Design component | Code |
|---|---|
| Coordinator (starts work, retries, budgets, freezes versions, compares, preserves the incumbent) | `fora/coordinator.py` (one process per problem and phase), `fora/run.py` (a baseline-then-improve pipeline per problem under one concurrency limit, summary) |
| Selection and release management | `fora/selection.py` (progressive, reliability-aware head-to-head), `fora/release.py` (release ledger, pointer, rollback, CLI), `fora/plateau.py` (unused search budget) |
| Two concurrent tracks per problem, cross-track comparison and release | `fora/tracks.py` (track runs, the cross step, bindings to the models actually used), `fora/config.py` (track model maps), `fora.toml [tracks]` |
| Evaluation engine (isolated runs, fixed checks, measurements; tests and scoring outside the search space) | `fora/engine.py` (`compose`, `evaluate`, `check`, `run_helper`; host-sleep reruns), `fora/docker_gate.py` (official image replay) |
| Research memory | `fora/memory.py` (`state/memory/*.jsonl`, A5's `state/memory_private/`) |
| Static rules for generated code | `fora/safety.py` |
| Generated instances and their coverage | `fora/instances.py` (generator contracts, witnesses checked by the published checker), `fora/infra_genrunner.py` (runs generators in the algorithm environment), `fora/coverage.py` + `fora/infra_detect.py` (schema features, measurements, `coverage.json`) |
| Shared records | `fora/types.py` (`Formulation`, `Candidate`, `Review`, `Kit`, `Strengthening`, `Report`, `Budget`, `Context`) |
| Model access and call records | `fora/llm.py`, `Context.ask` (charges the budget, records `calls.jsonl`) |

## Section 1 · Roles

| Role | Module | Main deliverable in code |
|---|---|---|
| A1 literature reviewer and formulation author | `fora/agents/a1_formulation.py` (+ `a1_prompts.py`, `a1_text.py`), literature stage `fora/agents/a1_literature.py` (+ `fora/literature.py`, `fora/dossier.py`) | Literature dossier (cited, verified or labelled), `Formulation` with requirement ids, ranked `Method`s answering the four questions and citing the dossier, cut families, variant differences |
| A2 systems programmer | `fora/agents/a2_programmer.py` (+ `a2_prompts.py`, `a2_static.py`, `a2_integration_check.py`) | Runnable `Candidate` (requirement-to-code `mapping`, feasible fallback), `repair`, `integrate` |
| A3 algorithm evolution | `fora/agents/a3_evolution.py`, `fora/evolve_worker.py`, `fora/evolve_*.py` | Candidates better than the baseline on training |
| A4 OR researcher | `fora/agents/a4_research.py`, `fora/agents/cut_validator.py` | `Strengthening` modules (`separate()`), validity arguments, admission per family |
| A5 independent checker | `fora/agents/a5_checker.py` (+ `a5_runner.py`) | `Kit` (invariants, verifier, tiny and stress cases), `Review`s at C0-C5, `disclose` |
| A6 adversarial generator | `fora/agents/a6_adversary.py` (role `a6`; `fora/instances.py`, `fora/coverage.py`) | Feature list + detector, a knob-based generator, TRAIN and VALIDATION cases with planted witnesses, the adversarial loop's defeating cases, `coverage.json` |

Ownership rules: A5 never edits a solver (it returns `Review`s); only `_Run.promote` / `_Run._release` in
the coordinator change the incumbent or write `algorithms/<slug>/solve.py`; A2 is the only author of solver
code changes outside the searches; A4 owns its modules and their arguments.

## Section 2 · Workflow

| Design step (track flowchart, "inside each track") | Code |
|---|---|
| Freeze the problem, limits and incumbent | `build_context` (problem, settings, budget, deadline from `state.json` clock), `_Run` (state, kit, reviewed formulation) |
| A1 proposes a formulation; A5 records independent expectations (in parallel) | `_Run._baseline_body` step 1: `a1.formulate` (literature stage first, then the formulation), `a5.prepare` and, with `[data] gate > 0`, A6's datasets (`_Run._a6_datasets` -> `a6.build` without an incumbent) in three threads; A5 sees only `Problem.spec_text()` |
| C0 · A5 accepts the formulation? Revise -> A1 | `_Run.c0` (bounded by `formulation_revisions`) |
| A2 builds a runnable solver | `_Run.build` -> `a2.build(gate=)` for the rank-1 method (`a1.next_method`); the build must answer the feasibility gate (feature-rich witnessed TRAIN cases) before C1 |
| C1 · first run; model defect -> A1, code defect -> A2 | `_Run.develop`, stage C1: first public case + tiny + regression + gate cases, `a5.review_first_run`, routing by owner |
| C2 · baseline passes reviewed tests? Repair -> A2 | `_Run.develop`, stage C2: public + tiny + regression + stress + gate cases, `a5.review_baseline`, `a5.disclose` |
| Freeze the reviewed baseline | `_Run.freeze` (state `baseline` = `incumbent`), then an early C5 release |
| A6 builds training cases; A5 verifies them | `_Run.synthetic` -> `a6.build`: analysis, generator, TRAIN and VALIDATION (reused from the baseline phase when the gate made them), then `a6.challenge` against the incumbent; witnesses checked by the published checker inside `fora.instances`; datasets checked disjoint (`_disjoint`) and recorded; `coverage.json` (deviation 2) |
| Failures go back to their owner until resolved | `_Run.block_defeats` (A6 feasibility defeats -> blocking regression cases), `_Run.repair_failures` (ablation owner, `develop` in repair mode, state `repairs`); see "Feasibility first and failure-driven repair" |
| A3 evolves the method; A4 explores mathematics when useful | `_Run.searches`: `a3.evolve` and `a4.research` in two threads from the same frozen baseline; A4 only if `a4.applicable`, else A3 gets A4's iterations and calls |
| C3 · A5 reviews proposed changes; A2 integrates; C4 | `_Run.admit` (validator checks, `a5.review_validity` of the general proof of every family not refuted), `_Run.integrate` (`a2.integrate`), `_Run.choose` (`a5.review_candidate`, C3 or C4) |
| Compare B, H, C and HC | `_Run.compare` (`fora.selection`: screen, full runs, reruns, gates, profiles) -> `comparison.json` |
| Compare with the incumbent; C5; promote or keep | `_Run.choose`, `_Run.promote`, `_Run.release` / `_release`, `_Run.revert` |

Process model: `fora.run` runs every problem as one pipeline, `python -m fora.coordinator <slug> --phase
baseline` then `--phase improve`, with `[run] concurrency` pipelines at once; a problem starts its improve
phase as soon as its own baseline phase ends (no barrier between problems). Inside a coordinator, parallel
steps are threads; A3 and A4 each start their own OpenEvolve process with its own folder, population,
seeds and checkpoints. Each problem has its own run folder, reserved exclusively (`<time>`, `<time>-2`, ...).

## Section 3 · From literature to a baseline

| Design item | Code |
|---|---|
| Four questions per method; exact / relaxation / restriction; requirement ids | `Method` fields `applies`, `resources`, `reproducible`, `experiment`; `Formulation.model_kind`, `Requirement` |
| Method portfolio ranked so A2 gets a feasible solution early | `Formulation.methods` (rank 1 first); the coordinator tries them in rank order (`_Run.next_method`) |
| A2: requirement-to-code mapping, I/O outside the evolvable parts, time reserve, fallback | `Candidate.mapping`; generated-solver contract in CONTRACTS.md (EVOLVE-BLOCKs, deadline rule, never raises) |
| Tool table (HiGHS, CP-SAT, root separation, graph search) | A1/A2 prompts; `uses_mip` solvers export `export_model`/`to_variables` and call `separate()` at the root |
| A6 generation and difficulty | See "A6 and the datasets" below |

## A6 and the datasets

**Inputs.** A6 receives `Problem.spec_text()` (statement, instance and solution schemas, limits), the structure
of the public instances (`instances._profile`, never raw data) and, in its adversarial rounds, a table of run
outcomes of the incumbent (status, objective, witness objective, score, seconds, the checker's one-line
message). It never sees A1's formulation, A2's or A3's code, or the sealed stress sets.

**Features (schema coverage).** Two sources, both from the specification:

| Source | How | Ids |
|---|---|---|
| Schema (framework, no model) | `coverage.schema_features`: a field of `instance_schema` that is null, empty, absent or always false in every public instance (an optional field or constraint family the examples never use), or a boolean always true | `S1`, `S2`, ... |
| Statement (A6, role `a6:analysis`) | constraint families (optional ones first), optional fields, structural variations, value ranges, edge cases; A6 also writes `detect(instance) -> {id: bool}` | `F1` ... `F14` |

For hoffman1993 the schema pass alone finds `has_base_constraints` (always false) and `base_constraints`
(always null); nothing in `fora/` names a problem.

**Generator contract 2** (`fora/instances.py`): the module declares `SIZE_MAX` (the largest realistic size, as a
multiple of the largest public instance: it calibrates the size axis and is NOT a cap) and `generate(seed, knobs)`
with four independent axes and the features. **No size cap** (the user's decision 4): a size level may exceed 1
(beyond SIZE_MAX), `infra_genrunner` no longer clamps SIZE_MAX or refuses large instances, and a generator must honour
any size; a case is valid at any size, and a solver that does not answer it in time scores 0 there, as on the site:

| Knob | Meaning | Range |
|---|---|---|
| `size` | main dimensions as a multiple of the largest public instance | callers give a level >= 0 (1 = SIZE_MAX, above 1 larger still); the runner maps it to `SIZE_MAX ** level` |
| `density` | alternatives per element (choices per element, nonzeros, arcs per node) | [0, 1], 0.5 public-like |
| `tightness` | slack of binding limits against the planted witness; 1 = barely feasible | [0, 1] |
| `hardness` | decoys, near-ties, symmetry, scarce feasible completions | [0, 1] |
| `features` | `"all"` (every optional feature active), `"none"` (as the public instances), or ids | |

The generator plants a witness for every case; the published checker (A5's verifier without one) must accept
it, else the case is **feasibility-unknown**: it is never counted as a defeat or a solver defect (A5 records an
infeasible answer there as an unverified, non-blocking hypothesis). Every case's knobs, the generator's own
`measures`, bytes and witness are recorded in `records.json` beside the cases. A generator that returns no
witness, ignores `size`, or leaves a required feature unexercised gets a repair (`instances.make(assess=...)`,
up to `[data.adversary] repairs`). Contract 1 (`generate(seed, scale)`) still runs (a generator whose second
parameter is not `knobs` receives the size multiplier as `scale`).

**Datasets** (`fora.toml [data]`, all knob levels), disjoint by construction and by check (amendment P0·3: see
[Dataset hygiene](#dataset-hygiene-amendment-p03)):

| Dataset | Made by | Seed block, names | Used by | Weight |
|---|---|---|---|---|
| TRAIN | A6 generator | 10,000,000 + run seed, `train-k<i>-<seed>`; optional holdout `holdout-*` (20,000,000); adversarial defeats `adv-train-*`; their twins `adv-twin-*` (40,000,000); the scale ladder `scale-k<i>-<seed>` (130,000,000; P1-b, made with the saved training generator before A2's first build) | A3/A4 searches, A2's gate (the largest scale case too), the reference run | 0% |
| VALIDATION | A5's ordinary generator (`a5:validation`) | 80,000,000 + A5's suite seed + 1000 x draw, `val-k<i>-<seed>` | the comparison only | 70% |
| ADV_VALIDATION | A5's adversarial generator (`a5:adversarial`) | 90,000,000 + ..., `hard-k<i>-<seed>` | the comparison only | 30% |
| C2 stress | A5's private generator (role `a5:stress`, contract 2) | 50,000,000 + A5's seed, `stress-k<i>-<seed>` | C2 and the comparison's feasibility gate (sealed) | 0% |
| C5 final suite | A5's private generator, fresh for every C5 attempt (no model call), plus `[data.suites] final_typical` typical case(s) from A5's ordinary generator; frozen with the checks of a validation suite, each case against the lineage (version, fingerprint) of the generator that made it, nothing certified while exposure is UNKNOWN | 60,000,000 + A5's seed + 1000 x attempt, `final<attempt>-k<i>-<seed>`; 100,000,000 + ..., `final<attempt>-t-k0-<seed>` | that C5 only (sealed), native and in Docker | 0% |

The coordinator drops any generated case whose name or content hash repeats another dataset (`_disjoint`), and the
suite store rejects any input it has seen before under any role, run or track (canonical hashes). Each dataset is
recorded in `state.json` `datasets` (maker, purpose, case names, content hashes, witness count; the adversarial
loop's probes, kept defeats, twins, minutes and calls; every suite and C5 final set with its suite id).
`coverage.json` (rewritten at
the start of the improve phase and at every C5) reports per dataset the cases, witness rate, size range
relative to the largest public instance (entities), largest dimensions, knob ranges and how many cases exercise
each feature, plus **gaps**: a required constraint family or optional field that a generated dataset (train,
validation, adversarial validation, stress, final stress) never exercises. It holds counts only, so sealed names
stay out of it; the per-case measurements are kept in `a5_private/coverage-rows.json`.

**Adversarial loop** (`a6.challenge`, start of the improve phase, `[data.adversary]`):

1. Ladder (no model call): each axis raised on its own from a common base (size level 0.6 and 1.0; density,
   tightness, hardness 1.0 at size 0.4), then all together, every optional feature active.
2. The incumbent's exact package runs on each probe with the public time limit (engine, never shown to A6).
3. A probe with a witness **defeats** the incumbent when it fails (crash, memory, invalid or infeasible), times
   out, answers with empty decisions, or scores below `1 - gap` against the witness objective.
4. Up to `rounds` A6 rounds (one `a6:adversary` call each): A6 reads the outcome table and proposes `probes`
   new settings, optionally a revised generator (adopted only if it passes the safety filter and produces a
   witnessed case).
5. Up to `keep` defeats (failures before gaps, at most half per axis) join TRAIN; a fresh twin of each (same
   knobs, new seed) joins TRAIN too, as a repair test (a new seed of a failed template is not independent
   validation; `[data.adversary] twins`).

Bounds: `minutes` (default 10) of wall clock, `rounds` A6 calls, and A6's call budget (`[budget] calls.a6`).
A round starts only when an A6 reply plus one probe run still fits, and the A6 call's deadline is the loop's
own (a hanging endpoint cannot stretch it). Probe outcomes measured while the host was suspended (wall-clock
minus monotonic time over the round's runs above 2 s: solvers read the wall clock, the engine's timers are
monotonic) are recorded as suspect and never counted as defeats. A generated case whose witness exceeds the
16 MB solution limit is dropped (no valid answer fits).

### A1's literature stage (the dossier)

The design asks A1 to "use the cited paper, follow-up research and relevant open-source projects to identify
methods" and to link "the paper, section or equation" (Q3). Before this stage existed, OpenAlex and Semantic
Scholar answered 429 to every anonymous request, arXiv rarely holds the OR journal papers the problems come
from, and the run of 2026-12-20 found 0-10 off-target abstracts per problem, never the source paper; nothing
downstream used them. The stage replaces that search.

| Part | Code | Choice and reason |
|---|---|---|
| Retrieval | `fora/literature.py` (`Library`) | **Crossref** (keyless; INFORMS, Elsevier, Springer, Wiley metadata, some abstracts): identifies the source paper and checks citations, DOIs in batches of 20 per request. **arXiv** (keyless, 3 s apart per its terms): preprints, title checks. **OpenCitations** (keyless): works citing the source paper, i.e. the follow-up research, with titles from OpenCitations Meta. **OpenAlex** / **Semantic Scholar** only with `OPENALEX_API_KEY` / `S2_API_KEY` (their anonymous quota answers 429). Not used: DBLP (serves an anti-bot challenge page to scripts), Unpaywall (needs an e-mail), DataCite (slow, mostly datasets), the FrontierOR white paper's bibliography (it cites only barnhart2000 among the portal problems, so it cannot map slugs; the slug is mapped generically by `paper_hint`: author + year) |
| Privacy | `literature.USER_AGENT`, `_fetch` | generic User-Agent `fora-literature/0.2`, no mailto or e-mail anywhere, only queries about the public problem; keys sent only to their own service, stripped from cache keys and files, never logged |
| Cache | `<state>/literature/http/<service>/` | every answer, including "not found", reused for `[literature] cache_days`; reruns and other problems re-query nothing |
| Pacing | `<state>/literature/pace/<service>.time` (file lock) | request starts to one service spaced across all coordinator processes, Crossref about 1/s (its public-pool header says 1 per second), arXiv 3 s; within a problem one request (and its retry) at a time per service |
| Failures | `_fetch` | one retry per request (a 429 waits Retry-After, capped at 5 s), then the service is skipped for the rest of that problem's stage; 400/404 are "not found", not failures; an HTML page instead of JSON is a failure. `[literature] seconds` caps retrieval per problem (the clock is paused during the synthesis call) |
| Stage | `fora/agents/a1_literature.py` (`review`, `build`; CLI `python -m fora.agents.a1_literature [slugs]`) | role `literature`, own models and call budget (`[literature]` in `fora.toml`, default 4 calls: plan + synthesis, one format retry each). Plan: problem class, the source-paper guess, up to 14 works the model knows, 6 topic queries. Retrieval (three parallel tasks): the source paper (the guess checked, else a Crossref search by the id's author within +-1 year; accepted only with that author and a year within 2), the named works checked, topic searches (kept if they share two content words with the problem), works citing the source (top 10 by relevance). Synthesis: from at most 40 numbered records with abstracts where available. Works it adds are checked too |
| Verification | `literature.judge`, `verify_many` | verified = title similarity >= 0.85 and an author surname in common (without authors: similarity >= 0.92 and the year within 2); a year more than 2 apart refutes. Checked by DOI first, then a Crossref citation search, arXiv title search, then the keyed services. An unverified work keeps no DOI (an invented DOI is never repeated as real) |
| Dossier | `fora/dossier.py` | `<run>/literature/dossier.json` + `dossier.md` (+ `retrieval.json` with every record and check). Entries L1.. (the source first) with status, how verified, role, contribution and its basis (abstract / model knowledge / title only); the source block (DOI or why not found); variant differences (follow the challenge); methods with `fit` (10-300 s, 2 vCPU, pure Python) and implementation notes; construction, neighbourhood and repair ideas; inequality families; decompositions; preprocessing; bounds; benchmark sizes. Every item keeps its sources; an item without a verified source is labelled UNVERIFIED. Record ids the model writes in free text are rewritten to dossier ids |
| Reuse and memory | `review` | resumes from the run folder; reuses `<state>/literature/dossiers/<slug>-<statement hash>.json` when `[literature] reuse` (no new calls); new dossiers add one `literature` record (works with status, methods, families, variant assumptions) to research memory |

How the dossier is used, through one helper (`dossier.section(run_dir, consumer)`, never raises, "" without
a dossier):

| Consumer | What it gets | Where |
|---|---|---|
| A1 formulate | the whole dossier, compact: one line per item, at most 6 per list, without abstracts and implementation notes (those stay in `dossier.md` and go to A2) | `a1_prompts.formulation_messages(dossier=)`; each `Method.sources` lists the dossier ids it follows, checked by `parse_formulation(sources=, require_sources=)` (unknown ids and a portfolio that cites nothing are sent back); `resources` (Q2) must say why the method fits 60 s, 2 vCPU, pure Python versus the paper's setting; `Formulation.literature` = the source + the cited entries with their status; `a1/literature.json` keeps method -> sources (id, title, DOI, status). A revision that omits `sources` keeps them |
| A2 build / repair | the method's cited entries, the two dossier methods closest to it (name and plan words, then shared sources other than the source paper, then kind) with their implementation notes and fit, construction ideas, preprocessing | `a2_prompts.literature_text` after the method section |
| A3 | construction, neighbourhood, repair ideas and heuristic strategies | `a3_evolution.system_message(literature=)` for the components and strategy levels (not the parameter level) |
| A4 | inequality families, decompositions, preprocessing, bounds | `a4_research._seed_prompt` and `research_system`; the fixed validator still decides validity |
| A5 | nothing | the checker stays independent: `section("a5")` is empty and `a5_checker.py` never reads the dossier (it sees only `Formulation.text()`, which has no dossier content) |
| Coordinator | a history event `A1 literature` with the summary | `_Run._baseline_body` |

Competition rules: literature is used only at development time; no generated solver can reach the network
(engine sandbox, static safety rules). The benchmark dataset's reference code (`gurobi_code.py`) and
mathematical-formulation files are not read. Nothing names a problem: the source paper is found from the
id's author and year and the statement.

Measured on the 8 portal problems (2026-12-20, 4 at once, cold cache): the source paper found for all 7
problems whose id names one (stocksim2026 names none), 11-20 verified references each (5 unverified of 137,
all labelled); Crossref 137 requests, arXiv 60, OpenCitations 18, no 429 and no failure; retrieval 31-88 s
per problem, the stage 5-6 min (two model calls); 2 model calls per problem, 0 on reuse.

Limits: claims about a paper's content come from abstracts (Crossref has them for INFORMS and Springer,
rarely for Elsevier) or model knowledge, never from full texts, so "verified" means the work exists, not
that the claim is right; the labels say so in every prompt.

## Feasibility first and failure-driven repair

Why: the released hoffman1993 solver answered A6's cases with active base constraints with empty
`selected_rotations`, and the wang2019_lmts solver answered all four adversarial cases and a final-set case
with empty trips; both were rejected as infeasible (score 0; on a public instance, 0 for the problem). The old
small datasets never activated these constraint families, C2 never saw such a case, and A6's defeats were
training evidence only: nothing sent them back to an author.

| Part | Code | Decision and reason |
|---|---|---|
| Contract | CONTRACTS.md (generated solver contract), `a2_prompts.CONTRACT` point 4a, `a2_prompts.SYSTEM`, `a1_prompts.SYSTEM`/`FORMAT` | A solver always answers in time; its first phase reaches a feasible solution with a construction that honours every hard constraint family, optional ones included (exact feasibility model, constraint-aware greedy with repair, or a feasibility search), with reserved time; it never returns empty decisions without a proof of infeasibility. Stated once for the generated code and once for each author, so no agent has to infer it |
| A1's methods | `Method.feasibility`, `a1_formulation._feasibility`, shown in `Formulation.text()` (A2, A5) | Required, and it must name at least one constraint requirement id: the strategy is tied to the requirement list A5 reviews at C0. A revision that omits it keeps the earlier one. The dossier's construction and repair ideas go to A1 (whole dossier) and to A2 (`dossier.for_a2` now adds repair ideas) |
| Failure classes | `fora/feasibility.py` (`classify`, `emptiness`, `FEASIBILITY`) | `empty` (no decision entry, or fewer than 5% of the witness's when it has at least 20) is its own class, apart from `infeasible`, because its fix is a construction, not a model correction. A5's `_classify` reports it (`outcome` "empty", finding "EMPTY decisions", locked, witness = the case), A6's `classify` and the coordinator's failure signature use the same function, so a repeated empty answer and a repeated infeasible answer count as different failures. An empty answer the checker accepts is a failure only when the case has a witness and the answer scores below 1 - gap against it |
| Feasibility gate | `a2._run_gate`, `a2_prompts.gate_message`, `_Run.choose_gate`, `[data] gate` (default 2) | A6's datasets move into baseline step 1 (in parallel with A1 and A5, no extra calls: the improve phase reuses them, `a6.build(existing=)`). The gate is the `gate` witnessed TRAIN cases with every optional feature active, smallest first (they run at every A2 attempt). A feasibility failure there goes back to A2 at once (a2:fix) with the class, the checker message, the witness objective and the case's structure; a candidate still failing is only the fallback, and C1/C2 run the same cases so A5 attributes it. A2 now sees TRAIN results and structure (never VALIDATION or stress) |
| Blocking | `_Run.block_defeats`, `fora.selection.feasibility_failures` (used by `selection.gates(direction=)`, `_Run.blocking_failures`, `_Run.enforce_blocking`), `[data.adversary] block` (default `"feasibility"`) | The user's open question, as a switch. Default: an A6 defeat with a planted witness that is a feasibility failure (empty, failed, timeout) becomes regression case `block-<name>`; a feasibility failure on any known-feasible regression case overrules a C1/C2 PASS or HOLD (REVISE, A2), fails the hard gate of every selection and release head-to-head (`fora.selection.gates`: known-feasible cases may not fail, miss an output or answer with empty decisions) and fails the C5 gate, because such a solver scores 0 on a feasible instance. Quality-only (gap) defeats stay TRAIN/VALIDATION evidence; `"all"` adds them as regression cases that never block on quality; `"none"` is the old behaviour. A regression case of unknown feasibility never blocks here (it could be infeasible and stall every candidate) |
| Repair loop | `_Run.repair_failures`, `_Run.attribute`, `develop(start=, repair=)` | After A6's loop, the incumbent runs every known-feasible regression case. On a feasibility failure the owner is found by ablation: A4 when the failure disappears without the strengthening module (the module is excluded, recorded as a hypothesis with the witness), A3 when the frozen baseline passes (the A3 change is reverted to the baseline line; the cases are A3 training evidence), otherwise A1/A2 as A5's C2 review attributes. The C1/C2 loop then runs in repair mode from that candidate: owner routing, `same_failure_limit`, back to the model, and up to `[budget] repair_switches` (default 1) other methods. Every repaired candidate reruns all regression cases (C2 includes them, plus stress and the gate). A candidate that passes C2 and C5 becomes the new baseline and incumbent (the searches then start from it; the old ones stay in `verified`); otherwise the previous incumbent is restored and the failure is recorded in `unresolved` (the list of open issues; the problem itself never ends unresolved: see "Always a solver"). Every routed attempt is recorded in `state.json` `repairs` (failing cases, sources, owner, checkpoint, decision) and the history (stage `repair`) |
| Failure details (issues 04, 19, 20) | `fora/failures.py` (`detail`, `compact`, `witnesses`, `replay`), `RunResult.exit_code`/`signal`/`output_bytes`/`output_sha256`/`first_feasible_s` (`fora.engine`, `fora.docker_gate`), `release.recheck`/`replay` (`keep=`, `details`), `a2_prompts.report_text`, `a1_prompts.failure_evidence`, contract point 4b | Capture the failure before changing anything. Every run records the solver's termination (exit code, signal, timeout, memory, host sleep, missing output, elapsed and peak memory) APART from the published checker's outcome (feasible, infeasible with its message, checker error, or not run because there was no usable answer), and the exact output (kept path in the run folder, SHA-256, bytes against the 16 MiB limit, `engine.MAX_SOLUTION_BYTES`; above it the run is the measured failure `too_large`). The pin's qualification keeps its outputs in `pinned/qualification/` and its details in `pin.json`; rechecks, replays, C1/C2, the repair loop and comparisons keep theirs under the run. A2's repair and construction prompts and A1's revision prompt get one compact line per failing visible case (termination, elapsed/limit, peak memory, sizes, the checker's first line, the requirement ids the review ties to it); hidden suites never appear. The A2 contract (point 4b) adds what the restored failures showed: a complete answer first, validated before it is kept, the last validated answer kept through every improvement step, recovery time and recovery models that scale with the input (no fixed caps), and never an unchecked final construction attempt; an optional `FORA_PROGRESS feasible <s>` line gives the time to the first validated answer. `python -m fora.failures replay SLUG [--hash H] --out DIR` replays exact recorded bytes natively (read-only on the registry; output under DIR only) |

### Problems that keep failing (reviewer items P1-a, P1-b, P1-c, P2)

Why: on hoffman1993, wang2019_lmts and cordeau2006 every candidate of every method failed the same two or three
blocking regression cases at C1 (large, tight instances with planted witnesses the official checker accepts). A2 cycled
methods and fresh builds that started without the earlier lessons, A5 repeated full C1 reviews of identical failures,
the training cases A2 saw were hundreds of times smaller than the failing ones, and the tracks ended with A2's calls
spent before a verified baseline. CONTRACTS.md ("Feasibility failures and repair") states the rules; in short:

| Part | Code | Decision and reason |
|---|---|---|
| Feasibility-repair line (P1-a) | `_Run.feasibility_trigger`, `feasibility_seed`, `feasibility_line`, `a2.repair_feasibility`, `[repair] feasibility/defeated_by/attempts/lines` | With no eligible incumbent and a known-feasible blocking case failed by at least 2 distinct solvers (registry `failed_by`, the fallback designation, the failure history), the line replaces fresh method cycling: before the first build, when a method's same failure repeats on blocking cases, and after each method. It repairs the strongest available solver (the registry's fallback designation, or this run's best by the fallback criteria) with deterministic evidence only (no A5 call) until every public, tiny, known-feasible regression and gate case passes, then the normal C2, freeze and release. Inside a track a registry seed must be of the track's author family |
| Scale ladder (P1-b) | `a6.scale_targets`, `a6.scale_cases`, `_Run.scale_train`, `[data] scale/scale_regression/scale_gate`, the `"multiple"` knob level | Before A2's first build, A6's saved training generator adds TRAIN cases at the medium and large tiers of its size axis and at the registry regression cases' sizes; the largest joins A2's gate, so a build meets the real scale in its own loop. Sizes only are read from the regression cases; the cases are TRAIN of A6's lineage (disjoint from A5's suites) |
| Failure history (P1-c) | `fora/lessons.py`, `_Run.learn`, `history_start` | One entry per evaluated candidate (case, class, checker message, method, how it was made, what was tried) in `<run>/failure-history.json`, earlier runs of the same key copied in at the first phase; a bounded summary in every A2 build/repair/construction/feasibility prompt and A1's revisions |
| Evidence reuse (P2) | `fora/evidence.py`, `_Run.evaluate(reuse=True)`, `_Run.reuse_review`, `[repair] reuse_evidence/reuse_reviews` | A case result is reused only for identical solver bytes, input bytes, limit, checker and interpreter (store `runs/<slug>/_evidence/`, shared by runs, tracks and the final step; never C5 or comparisons; reuse is listed in the saved report); A5's REVISE is reused when a candidate fails exactly as the reviewed one did |

## Dataset hygiene (amendment P0·3)

The amendment ([FrontierOR-Agent-Architecture-Modifications.md](FrontierOR-Agent-Architecture-Modifications.md),
sections 3 and 5) separates development, ranking and final verification. Its dataset side:

| Part | Code | Rule |
|---|---|---|
| Roles | `fora/suites.py` (table in its docstring), `_Run.a6_cases`, `a2_prompts.HIDDEN_KINDS`, `_Run.visible` | A6 output is always `train` (A2-A4 diagnostics); regression and C2 stress are A5's checks; only `validation` (70%) and `adversarial_validation` (30%) are scored; the C5 final suite verifies one frozen winner. Scored rows never reach an author |
| Independent generators | `a5_checker.draw_suite` (`SUITES`, `CONSTRUCTIONS`), `instances.write_generator(construction=)` | Two A5 generators in fresh contexts: ordinary ("sample, then construct") and adversarial ("several planted solutions and decoys"), each repaired when it leaves a schema feature unexercised. Later draws run them on fresh seeds without a model call |
| Suite store | `fora.suites.Store` (`state/suites/<slug>/store.json`, file-locked, shared by runs and tracks; linked to the specification's shared exposure records, see the next row) | Canonical input hashes (key order, file name and integral floats ignored; a loose hash ignores list order), roles, generator version and construction family, seeds, knobs, limits, references (witness objectives), the checker's time and memory on each witness, features exercised, exposure history, disclosures, defective tests. `freeze` rejects unwitnessed, duplicate and previously seen inputs and empty suites |
| Exposure across worktrees (issue 09) | `fora.suites.Exposure` (`<registry>/<slug>/exposure/<spec id>/exposure.json`, file-locked; `Store.of(settings, slug, problem)`) | The registry spans worktrees, so exposure does too: every store write (register, freeze, expose, retire, bind, disclose) is mirrored, and every check (`freeze`, `available`, `honest`) reads both: a case used for training (or any unscored role) in one worktree never enters scored validation in another, renamed, key-reordered or with permuted lists. Generator lineage: a generator version (`types.digest` of its source; for TRAIN cases read from the dataset's `generator.py`) that made training cases can never make scored or final cases (a fresh seed alone does not establish independence: its cases are related training variants, dropped from the suite and left to development); `freeze(made_by=...)` checks a case made by another generator than the suite's against its own (a final suite's typical case, a cross-track suite's per-track cases). Evaluator-only: hashes, roles, runs, tracks, generator versions and families, suite status and exposure history; no input, no path, and no name of a sealed case. `python -m fora.suites share <state/suites> --worktree NAME --runs <runs>` copies an existing worktree's store into it; registry regression inputs are recorded there by `registry.add_regressions`. Unreadable or unlocatable records (a corrupt `exposure.json`, an error keying them) are exposure UNKNOWN, never empty (`suites.Unreadable`): the file is never overwritten (a copy is quarantined beside it as `exposure.json.corrupt-<sha>`), every write to it is refused until it is repaired or explicitly reset (`python -m fora.suites reset-exposure SLUG --why TEXT`, `Exposure.reset`), and no VALIDATION, ADV_VALIDATION or final case is certified unseen (`freeze` rejects the suite, `available` holds frozen ones back, `honest` drops them, each with the reason), so the comparison (and C5) holds for insufficient evidence; development-only uses go on in the local store and are reconciled after repair. **Seal (review P1, 22 December):** every write (under `exposure.lock`) moves the records' `serial` on and updates a seal in two copies, `exposure.seal.json` beside the records and `<registry>/<slug>/exposure-<spec id>.seal.json` outside `exposure/` (a file, never in a key folder): serial, sha256 of the exact bytes, a hash chain, entry counts, and during a write the pending version (seal, then records, then seal: an interrupted write is accepted). Missing records with a seal or a quarantined copy, records behind their seal (an older, emptied or restored copy) or different from it (edited, or written by code without the seal: a copy is held as `exposure.json.held-<sha>`), sealed records without their seal, and a corrupt or disagreeing seal copy are UNKNOWN. A brand-new specification (no records, no seal, no copy) starts empty; records written before the seal are sealed in place on first use (they gain `serial: 1`, nothing else changes; seal `how: migration`). Recovery is an operator decision: `reset-exposure` keeps whatever the file found still parses to, quarantines it and moves the seal on from the highest serial seen; `import-history ROOT... --rebuild WHY` resets and re-imports the training rows; each worktree's `Store.reconcile` pushes its own rows back. Every worktree sharing the registry must run the sealed code: a write from older code makes the records UNKNOWN until reset (which keeps its content) |
| Training history (issue 09, 21 December) | `fora.suites.generator_fingerprint`, `Store.reconcile`, `python -m fora.suites import-history ROOT... [--dry-run] [--report FILE] [--worktree LABEL]...` (`suites.import_history`) | **Fingerprint:** every generator row also keeps a normalized fingerprint of its source (syntax tree without docstrings; identifiers the module defines renamed by order of first appearance, per function for locals; comments and whitespace vanish), recorded by `register`, `share`, the import and `freeze` (`record["generator"]["fingerprint"]`, else computed from the generator's `path`); `freeze`, `available` and `honest` also refuse a generator whose fingerprint matches one that made training cases (a cosmetic change is a related training variant). **Reconcile:** `honest` and `available` first push the store's case and generator rows missing from the shared records (a write made while they were unavailable); never raises. **Import (migration):** reads, never writes, each ROOT's `runs/**/evolution/**/job.json`, `research/job.json` and `state.json` (`a5_private` skipped) and records the TRAINING rows in the current specification's shared records: exact and loose hashes, role `train`, run, worktree, generator version, fingerprint and family, plus an idempotent `history` entry per (worktree, source file, case name) with the original specification (`spec_changed` flag, else `unknown`) and the lineage (`unresolved` when no `generator.py` sits in the case folder or its parent: the run's own `cases/train*` and `cases/adversarial*` generators are then recorded with the train role). Recorded absolute paths are re-rooted under ROOT (else under the record's own run folder, for a run moved later; else read where recorded). Sealed rows are counted only, never named; duplicate content shares one record; a re-import adds nothing and leaves the file untouched; `--dry-run` writes nothing |
| Minimum sizes | `[data.suites]` | 3 ordinary and 2 adversarial verified cases (one spare knob each), 2 final cases (+ 1 typical). A short suite is recorded `sufficient: false` (the comparison holds); an empty or short final suite holds C5 |
| Freeze, retire, disclose | `_Run.validation_cases`, `close_suites`, `sync_decisions`, `Store.available` | Suites are drawn in baseline step 1 and frozen after A6's TRAIN is registered; a suite is handed to one comparison, retired after it (or when a state.json `decisions` entry lists it), and only then are its feasibility failures copied into regression. A used, retired, bound or overlapping suite is never handed out again: the next comparison draws a fresh one |
| Label check | `suites.honest`, `_Run.labelled` | A scored case survives only as a member of a frozen, unretired suite of its kind whose input was never seen in an unscored role |
| Checker cost | `instances.timed_check`, `checker_allowance`, `[data] checker_share` (1.0) | A test-validity rule only (decision 4): a case whose witness the published checker cannot judge within ITS OWN limits (the sandbox's 120 s checker timeout and 4 GB, the most permissive setting) cannot serve as a measurement and is dropped (measured and recorded per case); it is never shrunk or redrawn smaller, so it is no size limit. A witness above the 16 MB solution limit is dropped by the same rule. A checker failure on a contender's answer later is a defective test (store `defects`; C5 holds), never a solver failure |
| C5 | `_Run._release`, `_Run.final_stress`, `docker_gate.c5_cases`, `docker_gate.verdict` | See the C5 row of the checkpoint table |

## Section 4 · Independent checking

| Design item | Code |
|---|---|
| A5 starts from the problem only, before seeing A1's model or A2's code | `a5.prepare(problem, ctx)` runs in parallel with `a1.formulate`; the kit is frozen in `a5_private/coordinator-kit.json`. Its private stress generator follows contract 2 and is given the schema features; its tiny cases may fill optional fields that are null in the public instances (`a5._fits`) |
| Independent objective and invariants; run the published checker too | A5's verifier (`a5.verify`); the engine always runs the published checker |
| Checks disagree: investigate before accepting; a wrong test is corrected against its requirement | The checker judges A5's enumerated tiny solutions with the verifier's recomputed `objective_value` (decisions, not brute-force arithmetic); a brute force whose objective still disagrees with checker and verifier gets one repair (`a5._fix_tiny`). Disagreements are audited at prepare time on those solutions, and again in any review whose evidence shows a verifier-vs-checker disagreement (`a5._resolve_disputes`, role `a5:audit`): each kind of disagreement (its form plus the invariant ids A5's verifier cites, `a5._dispute_kind`) is audited once per verifier version, at most 4 audits per run. A corrected verifier is adopted only if it agrees with the checker on the disputed solutions and on every enumerated tiny solution; the kit is updated (`I-AUDIT` invariant, notes) and the evidence reassessed. The verifier compares numbers with a 1e-6 relative tolerance and reads an omitted entry of an id-to-quantity map as zero unless the statement requires every entry. **Deviation:** the published checker defines feasibility for scoring in the Main track, so a solution it accepts, to which only A5's own checks object, blocks nothing and is routed to no author unless an audit of that kind found the checker lax (a stated requirement it does not test); otherwise the objection is recorded as an unconfirmed A5 hypothesis (`a5._settle_accepted`). A checker rejection still always blocks |
| Revise means a reproducible defect | A critique finding about the candidate that the run evidence does not show must carry a counterexample `instance`; `a5._reproduce` runs the candidate, the checker, A5's verifier and A5's enumeration on it. A reproduced failure confirms the finding and becomes a permanent `regression` case (`_Run.keep_witnesses`); an unreproduced one is recorded as a hypothesis (`untested`) and cannot make the decision REVISE |
| Cross-review of each deliverable | C0 `review_formulation` (A1), C1/C2 `review_first_run`/`review_baseline` (A2), C3 `review_candidate` (A3), C4 `review_validity` + `review_candidate` with a module (A4, A2+A4), C5 `review_release` |
| Bind each decision to part, version, hash, author, reviewer, tests | A5 writes the review record `reviews/C<k>-<n>.json` (next free number, held-out names aliased); `_Run.review` finds it and writes `reviews/C<k>-<n>.binding.json` (checkpoint, subject id, author, the configured author and reviewer models, the models that actually answered (`author_models_used`: every call of the author's roles in the run so far; `reviewer_models_used`: A5's calls during this review; read from the run's `calls*.jsonl` by `tracks.binding_models`), `same_model` (any model in both), `same_family`, `track`, formulation version, phase, time) and a history entry; when A5 wrote no record (an error), the coordinator writes it. Inside a track a same-model PASS is rejected (becomes HOLD) |
| A changed artifact needs a new review | Every new candidate id (hash of solver + module) goes through C1/C2 or C3/C4 and C5 again |
| Reviewer unavailable: never mark an unchecked version verified | A review that fails twice becomes HOLD (never PASS); a budget-exhausted release review is HOLD |

Checkpoint table:

| Checkpoint | Trigger in code | What the coordinator does with the decision |
|---|---|---|
| C0 | after `formulate`, and after every A1 revision (also inside C1/C2 routing) | PASS: proceed. REVISE: `a1.revise`, re-review, at most `formulation_revisions` times, then proceed carrying the findings as open points. HOLD: proceed with the reviewed model, untested assumptions recorded in `state.formulation.untested` |
| C1 | first runnable candidate of a build or a rebuild | Report written to `a1/feedback-C1-<n>.json` and `a2/feedback-C1-<n>.json` even on PASS. PASS or HOLD: go to C2 (a feasibility failure on a known-feasible regression case makes it REVISE). REVISE: routing below |
| C2 | C1 passed, a repair of a C2 failure, or the incumbent in a failure-driven repair | PASS: freeze, release (in a repair: the new baseline and incumbent after C5). REVISE (or HOLD with an A1/A2 finding, or a feasibility failure on a known-feasible regression case): routing below. HOLD without an owner: candidate held, next method. `evidence["disclosed"]` -> `a5.disclose` |
| C3 | the proposed winner of the comparison without an A4 module | PASS and gain > `threshold`: promote. Otherwise rejected (recorded), next eligible candidate |
| C4 | each A4 family of a module with no undeclared, refuted or incompletely checked family (sample checks and per-instance certificates never approve one, issue 15); a proposed winner with an A4 module | Family PASS with A5's structured verdict: "sound", the proof's assumptions covered, no gaps -> `proved` (issue 15: a PASS without that verdict is not a proof); otherwise the module stays a hypothesis. Winner: as C3 |
| C5 | every release (the baseline early, then each promoted winner): one frozen candidate | A fresh final suite is drawn, frozen in the suite store and bound to the candidate. Two separate steps (see "Release path"): the deterministic checks (`a5.review_release`: public, the one required regression list and final cases natively; Docker replay of every public case, every required regression and the whole final suite; dependencies), then, only if they pass, the independent approval of these exact bytes (`a5.approve_release`, record `C5A`). Both PASS + gate: write the release. Outcome `block` (a confirmed failure): baseline -> back to A2 (failed final-set cases disclosed as regression cases after the decision); promoted winner -> revert. Outcome `hold` (an empty or short final suite, Docker unavailable or failing to run, a test the checker cannot judge, an unmeasured public case, an A5 HOLD): the incumbent stays, nothing goes back to A2. C5 never ranks or reorders other candidates |

C1/C2 routing (`_Run.develop`), from the owners of the review's confirmed findings (`_Run.owners`; not the
feedback keys, since A5 writes feedback for both A1 and A2 at every C1):

| Owners | Action |
|---|---|
| A1 only | `a1.revise` -> C0 on the corrected model -> `a2.build` afresh -> C1 |
| A2 (or A5/engine) only | `a2.repair` with A2's feedback and the report without undisclosed stress rows -> same checkpoint again |
| A1 and A2 | model first: `a1.revise` -> C0 -> `a2.repair` against the corrected model -> C1 |
| Same failure signature `same_failure_limit` times, or `repairs` repairs used | first time: back to the reviewed model (a fresh `a2.build`); second time: next method (`a1.next_method`); a frozen baseline whose release keeps failing stays the unreleased incumbent |

A failure signature is the failure class (`empty` apart from `infeasible`) plus the message prefix (digits
normalised) of every failed case, or the confirmed findings when every case passed. A repair or build that returns nothing counts as a repeated
failure.

## Section 5 · Worked example

Problem-specific and not code. The protocol it illustrates (counterexample, separate feedback, retest) is
the C1 contract of `a5.review_first_run` and the routing above.

## Section 6 · OpenEvolve searches

| Design item | Code |
|---|---|
| Distinct populations, prompts, budgets, seeds, checkpoints; same verified baseline | `a3.evolve(..., out_dir=evolution/)`, `a4.research(..., out_dir=research/)`, separate `.venv-evolve` processes |
| A3 levels (parameters, components, strategy) | `a3_evolution.PHASES` |
| A4 cut families, separation strategy; mapping; validity separate from performance | `a4.seed_module`, `a4.research`, fixed `cut_validator.py`, `Strengthening.admission` |
| Admission of a new family | `a4.certify` on small cases (first public case + tiny): the fixed validator certifies EVERY distinct cut generated there (`--max-certify 0`) and reports refuted cuts by index; the admission row keeps apart `refuted` (witness, refuted cut), `checks` (the per-instance sample checks) and `certificates` (instances where every generated cut was certified: that use only); a family not refuted stays `open`. Then `_Run.admit`: `a5.review_validity` of the general proof of every family not refuted, `proved` (under `proof`) only on PASS with the assumptions checked; `Strengthening.admitted()` requires every family `proved` (issue 15: before, a family whose first eight cuts were certified was admitted although a ninth could remove a feasible solution). Others are recorded in `state.hypotheses` and in memory as conjectures, and stay out of the solver. Issue 15 (all of the validator's output counts): the validator keeps, checks and certifies every distinct cut (no capped prefix; `--max-cuts` is gone) and reports every family; `a4.certify` adds a row for a family the module did not declare (`undeclared`), counts a refutation reported by a run that then failed, and marks a family `incomplete` when a generated cut was never checked (a failed run, a sampled certification, unmapped or malformed cuts). Only a definitive verdict (certified or refuted) counts in the validator's `checked`: a cut skipped because the deadline was near, or left without a certificate by its time limit, is counted `open`, one never certified `unchecked`, and any open or unchecked cut (or missing counts, `fora.types.cut_check_gaps`) makes the family `incomplete` in `a4.certify` and in `_Run.admit` (a row that is not fully checked is relabelled before any review), and `admitted()` refuses a `proved` row whose recorded checks are not complete (`fora.types.fully_checked`), so no proof admits a family on partial checks (before, nine cuts skipped for time were recorded as nine checked and the family stayed open for C4). `_Run.admit` rejects a module with an undeclared, refuted or incomplete family without any review; `admitted()` is false when the admission record holds an undeclared family or a declared family lacks its reviewed proof (`proof.accepted`, `verdict` "sound", `covered` true, no `gaps`). An admitted module is restricted to its families: `a4.restrict` appends the line `_FORA_ADMITTED_FAMILIES = (...)` to its text and `engine.compose` then wraps `separate()` (`engine.FAMILY_GUARD`) so that a cut tagged with any other family never reaches the model at run time, also on instances the validator never saw |
| No useful relaxation: budget to A3 | `a4.applicable(baseline)` false -> A3 gets `research_iterations` and A4's unused calls (recorded) |

## Section 7 · Evaluation and selection

| Design item | Code |
|---|---|
| Four-way comparison on the same instances and limits from a clean state | `_Run.compare`, a progressive head-to-head (see "Selection, releases and scheduling"): the anchor (I, the incumbent, or B when the baseline is the incumbent) against B, every A3 candidate (H, H2, ...), C (`a2.integrate(baseline, module)`) and HC (`a2.integrate(H, module)`), on public + validation + tiny + regression (+ the sealed C2 set), identical limits and reruns, fresh temporary folders per run; skipped and screened-out variants keep their reason |
| Correctness and reliability first | `selection.gates`: failed public case, failure on a known-feasible case (witnessed, baseline-solved, regression, tiny expected feasible, or solved by the anchor in the same comparison) in any run, a failed sealed case (counted, never named), missing output, a case feasible in some reruns but not others, a runtime margin below `min_margin`; plus a strengthening that is not the admitted module |
| Fixed, direction-aware references; failures score zero | `selection.plan`, before any contender runs: each scored case's reference is its checker-verified witness objective (`expected["witness_objective"]`); a case without one is excluded with the reason (missing reference, unverified witness); fewer than `min_ordinary` / `min_adversarial` referenced cases hold the decision; failures 0; unmeasured rows retried for every contender, then hold |
| Rank: quality, then reliability, then time | `selection.judge` and `selection.order` (amendment section 4): Q = 0.70 V (ordinary validation) + 0.30 A (adversarial validation), every other kind weight 0; the ordinary AND the combined gain above max(`min_gain`, noise), noise = half the largest repeat range per group; no scored case dropping more than `worst_drop`; ranking by Q (ties within `min_gain`), worst case, runtime margin; an eligible incumbent stays on an inconclusive result or a tie |
| Verify the proposed replacement | A5 C3/C4 review, then C5 (`_Run.promote` -> `_Run.release`), then the release contest against the registry's eligible incumbent (the same `selection.head_to_head`) and the post-release check |
| Only the coordinator updates the shared incumbent | `fora.release.publish(problem=, token=)` -> `fora.registry.publish`: atomic against the registry token the comparison saw (never from inside a track); `algorithms/<slug>/solve.py` stays a byte-identical local copy; submissions are built from the registry (`fora.submission`) |
| Data separation | see below |

Data separation as enforced by the coordinator:

| Data | Made by | Reaches |
|---|---|---|
| Public instances | portal | everyone, via the engine |
| Tiny cases | A5 | evaluations at C1, C2, references, comparison |
| TRAIN | A6 (`a6.build`, in the baseline phase when the gate is on), incl. adversarial defeats | A3 and A4 (with references and known solutions for public + train only); A2's feasibility gate (`gate` cases: results and structure) |
| VALIDATION | A6 (`a6.build`), incl. the defeats' fresh twins | the reference run, the comparison and A5's C3/C4 evidence; never A3/A4 (`search_refs`, `known_visible` exclude them) |
| STRESS (C2) | A5's private generator | C2 runs and A5's C2 reviews, and the coordinator's head-to-head as a feasibility gate (rows in `a5_private/comparison-sealed.json`, blockers count them without names); `_Run.visible` strips them from every report given to A2; stress results never enter memory or prompts (findings naming them go to A5's private memory) |
| STRESS (C5 final) | A5's private generator, fresh per C5 attempt | that C5's native run, Docker sample and review only; never C2's cases |
| REGRESSION | `a5.disclose` of failed stress or final-set cases; A5's reproduced witnesses; A6 feasibility defeats (`block-*`) | everyone; part of C1, C2, the comparison and C5; known-feasible ones block on a feasibility failure |

## Section 8 · Feedback, memory, stopping

| Design item | Code |
|---|---|
| First-run report to A1 and A2 even on PASS | `_Run.route_feedback` |
| Finding-owner table | C1/C2 routing above (A1, A2, both); A3/A4 rejections are recorded with the reason (`comparison.json`, memory `experiments`) |
| Minimum review record | `reviews/C<k>-<n>.json` (A5's Review: findings with observation, hypothesis, witness, owner, severity, retest; evidence) + `C<k>-<n>.binding.json` |
| Memory: literature, algorithms, mathematics, failures, experiments | A1's literature stage writes literature (one record per dossier), A1 mathematics; the coordinator writes `experiments` (baseline freeze, every promotion, rejection, release and revert with its reason), `failures` (confirmed findings with a witness), `mathematics` (admitted families; excluded ones flagged as conjectures) |
| One budget per problem; reserve for validation, stress and Docker replay | `Budget(calls, deadline)`; `state.clock` spans both phases (`coordinator.phase_clock`: a standalone run's elapsed phase time against `compute_minutes`, a paired track's absolute `deadline_at`); development stops `final_testing_minutes` before the deadline (`_Run.dev_deadline`); the search window also leaves room for the four-way comparison and the decisions (`_Run.searches`); `_Run.need` checks the time before each evaluation stage |
| Redirect A4's allocation when it cannot help | `a4.applicable` false -> A3 |
| Repeated failure | `same_failure_limit` -> back to the reviewed model -> next method; incumbent preserved |
| Plateau | A3/A4 `patience` (early stop inside the searches); then `fora.plateau.decide` on A3's unused budget: restart from the best with a new seed, restart on harder TRAIN cases when every program tied the seed, or stop (spare time to selection reruns); recorded in `search_decisions` |
| Deadline | `BudgetExceeded` in any stage stops generation; the incumbent is verified and released if it has not been; a problem without an eligible solver runs the guaranteed chain in its reserved window (`[fallback] reserve_minutes`; see "Always a solver"), never "unresolved". Model calls end at the budget deadline (`llm.chat(deadline=)`: no attempt starts after it, each request times out at it), and `fora.run` kills a coordinator still running `compute_minutes` (unspent) + `final_testing_minutes` + 15 min after its start, with every process below it and the Docker containers working on its run folder (`docker_gate.cleanup`); the kill is recorded in `state.json` (`kills`); a kill that leaves no solver in place marks the run `rescue-pending` and `fora.run` starts `--phase rescue` (the guaranteed chain alone, `[fallback] reserve_minutes` + 15 min under the watchdog) |

## Section 9 · Main Track boundary

| Rule | Code |
|---|---|
| Algorithms produced by the workflow | solver text only from model replies; `engine.compose` concatenates fixed hooks and loader. The loader writes the answer as compact JSON (`separators=(",", ":")`, one `json.dumps` call, written once; reviewer P0, 2026-12-22: the StockSim incumbent 14e906614129 wrote 20,709,117 bytes on a large adversarial case with the earlier loader's ", " and ": ", status too_large; the same answer is 13,893,474 bytes compactly, and its recomposition wrote exactly that, feasible, in 18.4 s); the replaced loader is `legacy-2`, so every earlier release still reproduces byte for byte. The loader runs inside `_fora_main()` and binds no module global: the earlier loader's `for _name in ...` replaced a solver's own `_name()` helper by a string at run time (found 2026-12-20: both regenerated hoffman1993 and wang2019_lmts solvers answered `{}` on every non-trivial instance through the loader, while solve() itself worked) |
| Sandbox: no network, 2 vCPU, 4 GB, per-instance limit | `engine.run_case` (thread caps, memory rlimit and peak measurement, 1,024 open files, kill at the limit: a run still going at its limit is a TIMEOUT even if it wrote an answer, at any instance size), `docker_gate.replay` at C5 (read-only file system, 64 MB /tmp, 256 processes) |
| When a solver must stop and answer (decision 4) | CONTRACTS.md generated-solver contract; `engine.time_budget` = max(0.5 L, 0.9 L - 1) from process start (8/53/269 s for 10/60/300 s); `a2_prompts.CONTRACT` points 3, 3a, 3b; `a1_prompts` and `Method.anytime` (required); `a2_static.clock_gaps` (module-level `_START = time.monotonic()` before third-party imports, read in a function); `a2_programmer.late_gaps` (a run past the deadline + 1 s is a gap) |
| A public failure zeroes the problem | C5 gate: every public case natively and in Docker must pass before a release; a Docker sample of the fresh sealed final set must not crash or answer infeasibly either |
| Stage 2 checkers private | A5's independent verifier and tests stay in the loop even with a published checker |

## Section 10 · Pilots

Not code: run `python -m fora.run barnhart2000 hoffman1993` and read `comparison.json`, `reviews/` and the
summary.

## Selection, releases and scheduling

Evidence from the run of 2026-12-20 (8 problems, all released, two A3 promotions): four A3 searches stopped
after about 20 children in ~13 minutes of a 100-minute budget because every program scored exactly the seed
(the solvers finished the tiny training cases in under 1% of the limit); the others spent 2-3 minutes per
child on full 60-second evaluations (12-23 children); one slow baseline held every improve phase back; two
`fora.run` invocations in the same second overwrote one summary; a lid-closed Mac produced runs whose
solvers saw the sleep as elapsed time.

**Incumbent preservation (5).** Every replacement is a head-to-head on the same evidence (cases, limits,
reruns), with the version that would stay as the anchor: the improve phase's comparison (anchor = the
incumbent), and the release contest (`_Run.contest`, anchor = the published version) when the version to
publish was not already compared with the published one (a rebuild in a new run, another run's release, a
legacy pointer, a candidate from another track). A loser is still verified: it enters the ledger as
`kept_out`, and the published version stays the default. Candidates from other tracks join the same path
(`compare` takes any number of challengers; a verified version of another run meets `contest` at its C5).

**One comparison rule for every replacement (amendment section 4)** (`fora/selection.py`, `[selection]`).
`selection.head_to_head` decides the improve phase's final comparison (`_Run.compare` / `_Run.choose`), the
release contest (`_Run.contest`) and the cross-track head-to-head (`fora.tracks.cross`). Screens before it use
development cases only (public, tiny, train, regression), never a validation case.

| Step | Rule |
|---|---|
| Plan (before any contender runs) | scored: ordinary validation (kind `validation`) and adversarial validation (kind `adversarial_validation`) cases with a checker-verified witness objective, the fixed reference; others excluded with the reason; fewer than `min_ordinary` (3) / `min_adversarial` (2): HOLD, nothing runs; one difficult case per group preselected for the repeats |
| Paired measurement | every contender on the same cases, limits, repeat schedule (`repeats` extra rounds) and seeds where solve() takes `seed`; the order alternates by round; times are the whole process (startup, imports, output, exit); unmeasured rows (host sleep, runner failure, missing row, checker error) rerun for every contender (`retries`), still incomplete: HOLD. Every attempt is kept, append-only (`measurement.attempts`, each `ok`, `solver` or `infrastructure`; issue 05): quality uses the matched attempt every contender ran, the gates, the incumbent's failures and the fallback ranking every valid observation, so a crash measured before a successful retry still blocks; infrastructure failures never count against a solver |
| Hard gates | every case of every kind: failed public case, failure or missing output on a known-feasible case, empty decisions on one (fora.feasibility), inconsistent feasibility across repeats, runtime margin below `min_margin` (5%) |
| Scores | official direction-aware score against the witness objective; repeats averaged per case, cases per group: V, A; Q = 0.70 V + 0.30 A (`weights`); noise per group = half the largest repeat range of either solver, combined 70/30 |
| Acceptance | ordinary gain > max(`min_gain`, ordinary noise) and combined gain > max(`min_gain`, combined noise); no scored case drops more than `worst_drop` (0.05) |
| Ranking | Q (differences within `min_gain` are ties), worst scored case, runtime margin; then A5's C3/C4 review in that order; the incumbent stays on an inconclusive result or a tie |
| Incumbent failure | a confirmed feasibility failure of the incumbent (public or witnessed case, in any attempt) suspends its hash in the registry (witness to the regression suite, staged packages invalidated), also when the decision holds for insufficient or incomplete evidence (issue 06); a checker error or a missing measurement alone never suspends (`RunResult.measured` is False for a checker that timed out, was killed, is unavailable or wrote no usable result, so `release.recheck`, `replay` and `post_check` list such a case as unmeasured, never failed: the rollback recheck, pin qualification, post-release check and registry replay hold instead of suspending); the no-incumbent rule applies |
| No eligible incumbent | the contenders passing every gate rank against the references; the best goes to C5 without claiming an improvement; none: outcome `fallback` (decision 3): every contender that ran (a suspended incumbent too) is ranked by the fallback criteria (`fora.fallback.rank`), the caller tries a rechecked rollback (`_Run.fallback`) and otherwise designates the best (see "Always a solver"); `unresolved` remains only for "no contender ran" |
| Historical versions (amendment section 1) | the release contest (`_Run.contest`) and a paired run's common comparison (`paired.finalize`) add every ELIGIBLE historical version of the problem from the registry and every QUALIFIED archived candidate (`registry.contenders`: eligible or qualified, not the incumbent, never suspended or with a recorded failure, each hash once), deduplicated by exact hash, on the same fresh frozen suites under the same rule; one that wins is a winner like any other (amendment section 5): its EXACT bytes go through C5 in their own folder (`coordinator.historical_release`: all public cases, the required regressions (the kit's, the other track's and the registry's suite) and a fresh final suite bound to them, natively and in Docker, A5's release review) and are re-published through the registry atomically against the token the comparison saw (`_Run.republish`, `paired._republish`); a C5 failure keeps the eligible incumbent and ranks no runner-up; the decision record lists them (`historical`) |
| Archived candidates (issue 03) | `coordinator.archived_versions`, `_Run.settle_archived`, `paired.finalize`, `_Run.contest`, `registry.qualify` | An archived solver imported as AWAITING qualification is never eligible through import. The paired run's common comparison and the release contest measure it once (counted once in the issue-13 reserve; the declared reduction drops archived candidates before the qualified and eligible versions), under the frozen protocol and the same hard gates as every contender: public cases, the one required regression list (the kits' and the registry's restored cases), the sealed gates, every attempt (issue 05). After the decision, whatever won: a confirmed feasibility failure suspends it (its failing cases join the regression suite, `failed_by`); every gate passed and every public and registry regression case measured, with authorship established (`recorded_authors`), qualifies it (`registry.qualify`, the comparison's own run as the recheck); unknown authorship: measured only, blocked from winning, never qualified or eligible. The comparison's own qualifications and suspensions are accepted by `own_update_token`, so they never stop its winner's publication. A qualified winner goes through the historical C5 (`historical_release`, the opposite-model approval); bytes without editable source run C5 with the solver body recovered mechanically (`recovered_body`: the fixed hooks and loader removed only when composing the body again reproduces the exact bytes). Results: `paired.json` `archived`, the contest's `archived`, state.json `archived` |
| Report (issue 16) | `selection.generalization`, in every decision: per-group scores (V, A, Q, case counts) of every contender; per challenger the contribution of each case family (an explicit `expected["family"]`, else the knob template `k<i>` of a generated case's name, else its suite; prefixed by the group) to its gain over the incumbent (or the fixed references), the largest contributing family, the result with that family removed (`depends_on_largest_family`), and repeat variability (noise per group, range and scores of each repeated case; sealed names never shown). The report agrees with the decision (issue 16): `report.decision` gives the full outcome and whether its evidence is `complete`, `insufficient` (below a minimum count, also when the plan holds before anything runs) or `incomplete` (a measurement missing after the retries); a challenger's `accepted` and `verdict` come from that full decision (evidence completeness, eligibility, every blocker), so a held comparison reports a hold everywhere. The suite without the largest family is decided again by `decide` on the remaining cases: the 3 + 2 minimum counts and the references are rechecked, the full comparison's blockers and incomplete measurements still apply, and a reduced suite below a minimum reports `insufficient` evidence, never a gain. Gains and contributions are descriptive only; promotion is the decision's alone: the 70/30 weights, the 3 + 2 minimum and the zero weight of public, training, regression and disclosed cases stay the protections; portal scores are never an input (retrospective reporting only) |
| Record | every decision in `state.json` `decisions` (`selection.record`: kind promotion/release/cross, contender hashes, cases with kind and content hash, suite ids, outcome, why, excluded cases, references, scores, the generalization report, the pilot settings); `comparison.json` and `paired.json` carry the report too |

The pilot numbers are fixed per experiment in `[selection]` and recorded in every decision.

**Progressive evaluation (18).** In the comparison: stage 1 screens every challenger and the anchor on
`screen_cases` (3) cheap cases, the smallest public case first, at `screen_share` (25%) of the limit (at
least `screen_min_s`); a challenger that fails a case the anchor solved, or scores more than
`screen_tolerance` (2%) below the anchor (paired: the anchor's screen objective is the reference) is out;
the best `finalists` (2) go to stage 2 (full limits, sealed set, reruns). Up to `max_challengers` (6) A3
candidates enter, instead of only the best one. In A3/A4's evaluator (`fora/evolve_eval.py`), each child first
runs on the job's smallest cases at reduced limits against the seed's screen run; a screened-out child gets
half its paired screen score as fitness (below every program that ran in full without failing) with the
reason and any crash output as artifacts. The screen is skipped where it would not save at least 40% of the
time (e.g. 5-second limits). When there is no challenger at all, the anchor is not rerun. The time reserved
for the comparison before the searches, and its stage checks, use 1.5 x the frozen baseline's measured time
per case in the reference run (capped at the limit; the limit where unmeasured), not every case at its full
limit: a solver that stops in a second no longer leaves its search without a window, and a slower challenger
is skipped by the stage check rather than waited for past the deadline.

**Release management (20)** (`fora/release.py`, the per-worktree history, and `fora/registry.py`, the shared
registry; amendment section 5):

| Item | Code |
|---|---|
| Versions on disk | `state/releases/<slug>/v<N>/solve.py` (the exact composed source), `release.json` (candidate, origin, run, scores, head-to-head, post-checks), `evidence/` (native and Docker C5 reports, comparison, head-to-head), `reviews/` (the version's C1-C5 records and bindings) |
| Ledger | `ledger.json`: every verified version with status `current`, `superseded`, `kept_out` or `rolled_back`; the lineage of current versions; every publish, keep-out, rollback, repair and post-check event |
| Pointer | `algorithms/<slug>/solve.py`, a regular file (the Main-track archive skips symbolic links) byte-identical to the current version; kept outside `algorithms/` are all other files (the archive zips the whole folder) |
| Publish | `release.publish(expected=)`: compare-and-swap on the current version under a per-problem file lock, so a concurrent run's publish is never overwritten unseen (the coordinator re-contests once) |
| Post-release check | after publishing, `release.post_check` on the submitted file itself: its hash against the ledger and (`[release] post_check = "public"`) a replay of every public case with the published checker; a failure rolls back automatically to the previous verified version (the run's incumbent reverts too); host-slept rows make it inconclusive, never failed |
| Legacy | a pointer written before the ledger existed is adopted as `v1 (legacy)` on first use, so it too must be beaten head-to-head |
| CLI | `python -m fora.release list | show | rollback [--to] [--data] | verify [--repair] [--run] | adopt` |
| Shared registry | `fora/registry.py` at `$FORA_REGISTRY`, else `[registry] path`, else `../registry` (the folder beside the worktree, resolved against the worktree root: every sibling worktree shares it; the test suite uses a registry under each temporary root): immutable records keyed by problem, specification, checker, environment digest and SHA-256 (bytes, editable parent artifacts, reviews, C5/Docker/comparison evidence, defects at release); eligibility apart from history (incumbent, eligible, suspended), every change bumping a generation |
| Suspension | `_Run.suspend_hash` where the coordinator confirms a blocking feasibility failure of the incumbent or published hash (the repair check of `repair_failures`, the comparison, the release contest, the cross step, the post-release check): never eligible again, witnesses join the registry's regression suite with `failed_by` = the hash, staged packages containing it are invalidated |
| Rollback | only to an eligible hash with a passing recheck of its bytes on the public cases and the one required regression list (`release.recheck`, `registry.rollback`: complete regression evidence (issue 07), the suite size and, when named, every current case; never a hash with a recorded failure); `_Run.fallback` proposes the most recent eligible version, else the guaranteed chain designates a fallback (a publication or rollback supersedes the designation) |
| Fallback designation | `registry.set_fallback` / `registry.fallback` (`fallback.json` per key, under the key's lock; history events; `view()["fallback"]`; snapshots include it): the best available solver when nothing is eligible, tier `fallback` or `last-resort`, with its unresolved failures; suspended hashes may be designated; never eligible, never an incumbent |
| Submission builder | `python -m fora.submission snapshot | build | verify`: one registry snapshot, only the requested problems, starter layout (`algorithms/<slug>/solve.py`, `frontieror.toml`), every SHA-256 checked against the recorded bytes, manifest beside the package. EVERY requested problem gets an entry (decision 3): the eligible incumbent (incomplete evidence flagged), else the registry's fallback designation, else the best record by the fallback criteria from recorded evidence (`fallback.rank_records`, any key of the problem); every non-incumbent entry is flagged loudly in the manifest (`status`, `flags`, `unresolved`, `fallback_entries`, `warning`) and on the console (`!!!`). Refuses only changed bytes, a stale snapshot, tampered registry bytes, a problem with no recorded bytes under any key, and required regression evidence that is neither verified nor empty; never uploads. **Freshness (issue 24):** the package is registered `pending` in `packages.json` before the last snapshot check and completed (`registry.package_ready`, under the packages lock, with the manifest's hash) only if nothing moved, so a regression that lands while staging or registering refuses the build and one that lands later invalidates it; snapshots carry each key's required regression digest (`registry.package_regression_digest`: canonical input, input and feasible-solution bytes, checker version per case, by the issue-07 seal's formula, so with every row sealed it is the seal's digest) and its evidence state: a package is built and verified only on evidence `verified` against its seal or genuinely `empty` (a removed, truncated or corrupt index, a lost or damaged seal, an unsealed index refuse the build and fail `verify`, whatever the solver hashes; a snapshot taken before this binding is refused), and each row records the evidence covering the current required cases (`coverage`: the authorizing C5 record by canonical input, else a passing recheck of these bytes by case name; missing coverage is flagged on incumbents and fallbacks alike) and its `recorded_failures`. **Verify (issues 22, 24):** `verify DIR [--data]` requires exactly one row (full SHA-256, status `incumbent`, `fallback` or `last-resort`) and one `algorithms/<slug>/solve.py` per problem of the package's snapshot, the same set and hashes as the registered entries, in both directions; `fallback_entries` exactly the flagged non-incumbent rows; a status that agrees with the snapshot; a completed, valid registration of this very manifest (found by `package_id`, so a copy is the same package); and each problem's key (recomputed from the manifest's data folder), generation, incumbent, fallback designation, required regression digest, recorded failures and lineage unchanged. Malformed data is a failure with its reason, never an exception; a stale package (with its registered manifest) is invalidated in the registry: rebuild from a fresh snapshot |
| Migration | `python -m fora.registry import-ledger <state/releases> --runs <runs>`: every version a record; current -> incumbent, kept out / superseded -> eligible, rolled back or with unresolved repairs -> suspended; idempotent, read-only on the source. **Restored evidence (issue 02):** each recorded failure name of a suspended version is resolved to its original input, feasible solution and limit (the run's `a5_private/coordinator-kit.json`, else `state.json` cases; paths re-rooted under `--runs`), the solution is checked by the published checker (`registry.verify_witness`, the key's checker version) and the case is copied into the key's regression suite with `failed_by` = that hash (`registry.restore_failures`); missing and invalid files are reported per version, never added; hashes suspended by an earlier migration are backfilled the same way; a second migration adds nothing (rows are keyed by canonical input, an identical record adds no attachment) |
| Regression suite | `<key>/regression/cases.json`: one row per CANONICAL input (`fora.suites.hashes`; a renamed or key-reordered copy only adds an alias), with the checker version, the published checker's verdict on the feasible solution, the origin and `failed_by` (every exact hash with a recorded failure on it). `registry.regression_suite` returns the cases and the rows whose files are missing (a caller holds instead of running fewer cases); `regression_cases` the readable cases only; paths fall back to the registry's own folder when the registry was copied or moved. New cases move the generation (snapshots taken before are stale) and invalidate every staged package carrying the problem (`invalidate_problem_packages`), and register the inputs (role `regression`) in the shared exposure records |
| Recorded failures | `registry.failures(key, sha)`; `python -m fora.registry replay SLUG SHA... [--suspend]` (`registry.replay_hash`, `release.replay`): the recorded bytes natively on the regression suite with the published checker; a confirmed feasibility failure is recorded against the hash (`failed_by`), `--suspend` suspends it. A hash with a recorded failure is never published, made eligible, rolled back to or qualified, whatever a later recheck says; a recheck naming the cases it ran (`release.recheck` `regression_cases`) must name every current case. `fallback.record_row` counts recorded failures as blocking |
| Archived candidates (issue 03) | `registry.import_candidate` (`import-package DIR --label`, `import-file`, `import-ledger --awaiting` for another worktree's ledger; `registry.requalify_loader`, `requalify-loader [SLUG ...] [--dry-run]` and the paired pin: a solver whose recorded failure is an answer over the size limit (`failure_evidence` class `too_large`) recomposed from its editable source with the current compact loader into NEW bytes with provenance `recomposed_from`/`loader`/`loader_from`/why and inherited authorship, the original record, failures and suspension untouched): exact bytes and provenance as candidates AWAITING QUALIFICATION in `<key>/candidates.json`; never eligible or incumbent through import (publish and add_eligible refuse them), no generation change; a manifest mismatch, a missing problem specification or an archive whose own problem data differs from the current key is an exclusion with its reason; editable source is kept only when it recomposes to exactly the archived hash (`engine.LOADERS`). Every hash an import sees gets a row in `<registry>/inventory.json` (imported awaiting, duplicate, migrated, excluded + reason; `python -m fora.registry inventory`). Sightings (archive, submission, ledger) go to `<key>/provenance.json`, which no ranker or prompt reads; portal scores are never recorded. **Authorship (issue 01):** every import records its author models and family (`info.authorship`, else an `authorship` attachment; `registry.authorship`): a fora version from its review bindings, else its source run's author calls (the record keeps the SOURCE worktree, so `coordinator.recorded_authors` reads that run); an archived solver from the call record of the folder its manifest names as its source (reviewing roles excluded); otherwise `unknown`, and its release review holds. `coordinator.recorded_authors` falls back to this provenance last |
| Qualification and contenders | `registry.qualify(key, sha, recheck=)`: an awaiting candidate whose exact bytes passed `release.recheck` against the CURRENT regression suite and the public cases (same key: compatible specification, checker and environment) becomes QUALIFIED; the generation moves (a running comparison must restart). `registry.contenders(key, exclude=)` is THE listing of historical versions for a comparison: eligible non-incumbent hashes, then qualified candidates whose qualification saw the current suite, each exactly once, never suspended or with a recorded failure. `_Run.historical_versions` (release contest) and `paired.finalize` use it; `paired.declare_budget` sizes the issue-13 reserve with `contenders(..., awaiting=True)` (eligible, qualified and awaiting archived hashes, each once: an awaiting one may be qualified before the final step; a qualification moves the token, so publication then needs a new comparison). Independent review and equal-budget validation then happen in the comparison and C5 like any historical version; a qualified winner is published like one (`publish` marks it `published`) |
| Dispositions (issue 03) | `fora/dispositions.py`, `python -m fora.registry dispositions [SLUG ...] [--evidence ROOT ...] [--inventory FILE] [--record] [--dry-run] [--report FILE]`: ONE disposition per archived hash (each key's `candidates.json` rows and the inventory's exclusions), the first of suspended > published > qualified > compared (a run decision lists its hash among the contenders it measured: its `measured` list, else its `scores`; or the comparison settled it measured only / not qualified) > excluded (a recorded failure, unreadable bytes, an exclusion reason) > deferred (the budget's `deferred.json` in the key folder, a paired run's declared reduction, or a run that reserved it in `budget.json` and recorded no common comparison including it; else "not yet offered to a comparison"), with its evidence or reason, run and decision id read from the evidence roots' runs (`budget.json`, `state.json`, `final/state.json`, `final/paired.json`) and ledgers. Authorship: the record's, else recovered from original evidence (ledger bindings and run calls, an archive manifest's source), else `unknown` with what was searched. `--record` is an idempotent migration (`--dry-run` plans only): `<key>/dispositions.json` under the key's lock, a `disposition` history event per changed row, recovered authorship as an attachment; never eligibility, candidates, the generation or the token. No portal score is read or recorded |

**Barrier removal (16).** `fora.run.run_pipeline`: one job per problem (its phases in order), at most
`concurrency` jobs at once. A problem's improve phase starts when its own baseline phase ends.

**Tracks start together** (`fora.run.pipeline` with `group`; used by `--tracks` and `--paired`). Measured
2026-12-20: `--paired` with 4 problems at concurrency 4 declared every problem's budget at launch ("tracks end by
22:55:33" for all four), but concurrency 4 runs 4 (problem, track) jobs, i.e. 2 problems; the other two would have
started around 22:55 with their track deadline already passed, and with per-track scheduling one problem's tracks
could start at different times (one on a free slot, the other after a slow track elsewhere). The choice: a
problem's tracks are one gang. It starts only when a slot is free for each of its tracks, and they start together
(within milliseconds), so both get the same window and the same machine load. Just before they start, `start(key)`
runs: a paired problem's ONE budget is declared there (`paired.declare_budget`, `budget.json`), so its clock and
deadlines count from when its work starts, never from launch; the pin (`pin.json`) is still taken for every problem
at launch. A track frees its slot when its phases end, except the last track of its problem, whose slot runs the
cross step or the paired finalize at once (before, that step queued behind the other problems' tracks while its
deadline ran). Gangs start in order (no overtaking, so none is starved). A concurrency below the number of tracks is
raised to it (logged). The alternative, sequential tracks with equal separate windows, was not chosen: the paired
budget covers both tracks in parallel, and running them side by side keeps their timings comparable.

**Interrupts** (`fora.run.interrupt`, `launch`, `Interrupted`). Ctrl+C (SIGINT; SIGTERM likewise) during a run used
to stop the running coordinators, after which the same pipeline jobs launched the next phase (the per-problem
pipeline lost `run_pass`'s stop-and-re-raise), and could queue a cross step, finalize or rescue phase; the process
went on until SIGKILL. Now `interrupt()` sets a stop flag (atomically with every launch's check-and-register, so no
child starts unseen), kills every running child with its process tree and Docker containers, and nothing further
is launched: no gang, phase, rescue, cross step or finalize (every launcher raises `Interrupted`, a BaseException
that the per-problem `except Exception` handlers let through). Each stopped coordinator's run records it in
`state.json`: status `interrupted`, `interruptions` (phase, started, `status_before`, why), the phase clock
closed, a history event. No summary is written; `fora.run` exits with code 130. A watchdog kill of a hung phase is
different and keeps its rescue phase (decision 3), unless an interrupt came too. Resuming an interrupted paired run
(`fora.run --paired --run-id ID`) keeps its declared `budget.json` and `pin.json` (`paired.resumed_budget`): the
tracks resume against the same absolute deadline (an expired one launches no phase), never a re-declared window.

**Unused search budget** (`fora/plateau.py`, `[plateau]`): after A3 stops with time and calls left,
`restart` (signal but plateau or iterations used: from the best program, new seed, at the level not yet
tried, else components), `harder` (every feasible program tied the seed exactly: harder TRAIN cases from
A6's generator with `[plateau] harder` knobs, no model call, references from the frozen baseline, recorded
as dataset `train_hard<k>`; never validation), or `stop` (window used, calls spent, `restarts` used up, less
time left than `patience` children need, or no signal even on harder cases). A stop with a quarter of the
window left gives the time to selection: one more rerun per contender. A4 is not restarted.

**Summary collision.** `runs/summary-<time>.json` is created exclusively (`-2`, `-3`, ... on a clash), and
each problem's run folder too.

**Host sleep** (`fora/engine.py`). A run whose wall-clock duration exceeds its monotonic duration by more
than `HOST_SLEEP_S` (2 s) was suspended: on macOS the monotonic clock stops while the lid is closed, but a
solver reading the wall clock stops early, and a timer measured on the wall clock can fire on wake. The
engine reruns it, at most `HOST_SLEEP_RERUNS` (2) times; if every attempt slept, the row is `host_slept`
(`RunResult.slept`, `attempts`), which is never a timeout or a defect: it is left out of `Report.quality`
and `time_share`, of every selection gate and score (pairwise), of A3/A4 fitness denominators (and not
reused from the evaluation cache); a public case not measured at C5 blocks the release with that reason.

Measured live (2026-12-20, `--no-docker`, small budgets, 37 model calls in all): **stocksim2026**, with the
earlier run's release adopted as v1: the new baseline won its release contest against v1 on 9 cases (4 sealed,
one rerun subset; weighted mean 1.154 vs 1.000) and became v2; A3 was flat on the public case (every program
scored the seed, which used 0.6% of the limit), so the coordinator made 2 harder TRAIN cases and restarted it,
which found 3 candidates; all 3 were screened (3 cases at 15/5/5 s), 2 ran in full with 2 reruns each
(the A3 stop gave its spare time to selection), and H2 won (1.0053 vs 1.0000, A5 C3 PASS), passed C5 and the
post-release check, and became v3. **toyknap**: v1 published and post-checked; A3 flat, harder cases,
restart, stop; the CLI adopted an earlier run's release (kept out), put it in front, detected and repaired a
hand-edited pointer, and rolled back to v1 (pointer byte-identical to the run's release).

## Two-track mode (`fora/tracks.py`)

`python -m fora.run --tracks [SLUG ...]` (or `[tracks] enabled = true`) runs the design's two tracks per
problem; without it nothing changes. The choices below are this build's; the reasons follow each one.

**Tracks are model maps** (`fora.toml [tracks.<name>]`, `config.track_models`). `authors` replaces the model
list of every author role (A1, A2, A3, A4, A6, `generator`, the literature stage), `checker` replaces A5's;
`models = {role = [...]}` overrides single roles. `opus-author`: authors `claude-opus-5-5`, checker
`gpt-6.3-astra` then `gpt-6.2-sol`; `gpt-author`: the reverse. A track whose checker list shares a model with
an author list is refused when it loads, so a fallback can never turn a review into a same-model one. Why a
map and not new code paths: every model call already goes through `Settings.models(role)` (`Context.ask`,
the A3/A4 OpenEvolve jobs, the bindings), so a track runs the unchanged pipeline.

**One run folder per track, nothing sealed shared.** A track is the ordinary coordinator with
`--set run.track=<name>` and run id `<run id>/<track>`: `runs/<slug>/<run id>/<track>/`. Each has its own
calls, literature dossier, formulation, A5 kit (verifier, tiny cases, private generator, C2 and C5 sealed
sets), A6 datasets, OpenEvolve populations, reviews and C5. Shared, by design: the public data, the
literature HTTP cache and reusable dossiers (`state/literature/`), the usage ledger, and research memory
across problems (A1 and the literature stage read memory with `exclude_problem`, so neither track sees the
other's records of the same problem). A track's C5 only freezes its finalist: inside a track
`Settings.algorithms_dir` is `runs/_tracks/<track>/algorithms/`; only the cross step writes
`algorithms/<slug>/solve.py`. The run id is the parent folder, so `latest_run` and the single-track
commands never pick a track folder.

**Budgets and scheduling.** Each track gets the whole `[budget]` (calls per role, `compute_minutes`), as the
design asks for comparable allowances. `fora.run --tracks` schedules (problem, track) units on the same
pipeline as single-track runs (`fora.run.pipeline`): each unit runs its baseline then its improve phase as
one job, at most `--concurrency` jobs at once, no barrier between problems; a problem's tracks start together
when a slot is free for each ("Tracks start together" above); its cross step (its own process, `python -m
fora.tracks cross`, `cross_minutes` of wall clock and `cross_calls` A5 calls per review) starts as soon as both of
its tracks have ended, on the slot of the last one. Inside a track the release ledger is
the track's own (`runs/_tracks/<track>/releases/`, beside its redirected `algorithms_dir`).

**Bindings record the models that answered.** `_Run.review` adds `tracks.binding_models`: the models the
author's roles used in the run (`A1` = a1 + literature, `A2+A4` = a2 + a4, ...) and the models A5 used during
this review, both read from `calls*.jsonl` (incrementally); without call records (mocked agents) the first
configured model stands in. `same_model` is any overlap, `same_family` the same for providers (claude, gpt).
Inside a track a PASS with `same_model` true becomes HOLD (`tracks.reject_same_model`): the design's "reject a
review by the authoring model, even through an alias or a fallback".

**Fallback when a model is unavailable** (`fora/llm.py`). Each model of a role's list is tried three times
(5, 10 and 20 s apart) on a transient error (timeout, connection, 429, 5xx) before the next one is tried. A 429 sets a per-process cool-down from its `Retry-After`; a
cooling model is tried after the others in later calls; a `Retry-After` longer than 90 s moves to the next
model at once, a shorter one is waited (at most 90 s, never past the deadline). Claude requests carry an
explicit output cap (`max_tokens` 32,000; `FORA_CLAUDE_MAX_TOKENS`) and every call records its
`finish_reason`. When a track's author model stays unavailable, its agents fail and the track ends
without a finalist (no verified baseline, or the incumbent kept; its own guaranteed chain records its best
candidate as a track-local fallback); the cross step then works
with the other track's finalist. Limit: each model plays a role in both tracks (Opus authors O and checks
G), so a full outage of one model from the start also leaves the other track's reviews on HOLD and it has no
finalist either; an outage that starts after a track froze its baseline does not stop that track.

**Cross step** (`tracks.cross`, record `runs/<slug>/<run id>/cross/cross.json`):

1. *Finalists.* A track's finalist is its incumbent with a passing in-track C5 (verified and released by its
   own cross-model A5). Without one the track is recorded without a finalist, with its reasons; the design's "if
   only one track has a finalist" case follows.
2. *Shared sealed evidence.* The public instances plus `cross_stress` (default 2) fresh cases drawn from
   **each** track's A5 generator (`a5.draw_sealed`: the `final_stress` knobs, seeds in a separate block, so
   never a C2 or C5 case of either track), witnesses checked by the published checker, content-disjoint from
   both kits. Both generators are used so that neither finalist is judged only on the distribution its own
   A5 tested.
3. *Head-to-head* (`fora.selection`, as in the improve phase). Every finalist, and the version published now
   (the release ledger's current `algorithms/<slug>/solve.py`, unless it is one of the finalists), runs the
   same cases from a clean state with the same reruns of the variability subset. Scores: the official score
   against the best objective any contestant reached, mean over runs, failures 0, case-class weights (public
   1, the shared sealed cases 0.5). Hard gates (`selection.gates`): public cases, witnessed shared cases and
   cases the published version solves, in every run; no case feasible in some reruns only; runtime margin. A
   case solved only by the other finalist lowers the score but blocks neither, so two finalists that fail
   different cases do not block each other.
4. *Cross review.* Each finalist is re-checked by the **other track's A5**: its kit (verifier, invariants,
   tiny cases; the other track's sealed sets are left out) and, by default (`cross_reviewer =
   "other-track"`), its model. That is `a5.review_candidate` at checkpoint `X5`, in a fresh folder
   (`cross/review-<track>/`), with the published checker and the reviewer's verifier on the shared evidence,
   the anonymised head-to-head and per-case table, an empty solver diff and the A5 critique. The binding
   (`X5-<n>.binding.json`) records the models that answered. With the default the reviewer is the finalist's
   author model in a fresh reviewing context (Opus re-checks the Opus finalist with the Opus-written kit of
   `gpt-author`), so that binding has `same_model: true`. That is deliberate: the finalist's approval is its
   in-track C2/C3/C5 by the opposite model (`same_model: false`); the cross review can only block, and a
   released solver has then passed both models. `cross_reviewer = "opposite"` keeps the other track's kit but
   asks the model opposite the finalist's authors (`same_model: false` everywhere).
5. *Failure.* A cross review fails on REVISE, or on HOLD backed by evidence (a dispute or a blocking
   unverified result). An objection of A5's own to a solution the published checker accepts is settled as a
   non-blocking hypothesis before the decision (`a5._settle_accepted`), so it never fails a finalist. A
   reviewer that could not answer (HOLD with only "critique unavailable") leaves the finalist **unreviewed**,
   not failed: it stays eligible behind every reviewed one.
6. *Release.* Eligible finalists (no gate blocker, review not failed) are ordered reviewed first, then in
   `selection.order` (mean within `threshold`, then worst case, runtime margin, spread). With a published
   version, a finalist stays in the order only if it beats it (`selection.judge`: weighted mean gain above
   the threshold and the run-to-run noise, no per-case drop beyond `worst_drop` / class weight); the finalist
   that is the published version stays and is re-checked. The first passes a final C5 (`_Run.release` in
   `cross/`: a fresh sealed set from the reviewer kit's generator, the reviewer kit's regression cases,
   Docker replay, dependency check, under the finalist's own model map) and is published through the
   release ledger (`fora.release`: `algorithms/<slug>/solve.py`, the post-release check, automatic rollback;
   the cross head-to-head is its evidence, so no second contest); a failure tries the next. With no eligible
   finalist, or none that beats the published version, nothing is written and the published version stays
   (`decision.kept`). With no eligible incumbent in the registry afterwards, the guaranteed chain designates the
   best available solver (`cross.json` `fallback`; see "Always a solver").

`cross.json` holds per track the authors and checker models, the models used, status, finalist (id,
origin, method, in-track release record) or the unresolved reasons; the shared evidence (cases per
generator, witnesses, dropped duplicates); the head-to-head rows; per review the record, decision, reviewer,
models used, `same_model`, failed/unreviewed, findings; the order, rejections, release attempts, the
decision and why, and calls and tokens per model. `fora.run --tracks` prints and saves
`runs/summary-<time>-tracks.json` (per problem and track: status, finalist, head-to-head quality, cross
review, calls, tokens; calls and tokens per model).

**Cost.** Each track spends what a single-track run spends, so two tracks cost about twice as much, split
evenly between the two providers: Opus is the author of one track and the A5 of the other.

| Measured on 2026-12-20 | Calls | Tokens |
|---|---|---|
| Single track, default `[budget]`, 8 portal problems (GPT only, before A6 and the literature stage) | 28 per problem (A3 17, A5 7, A1 2, generator 2, A2 1) | 0.76 M per problem (A3 0.64 M) |
| Two tracks, toyknap (small caps; A3 search skipped for lack of time, literature off) | 25: Opus 12, GPT 13 | Opus 128 k, GPT 99 k |
| Two tracks, hoffman1993 (small caps; one opus-author retry after a too-small A1 cap; A3 2 GPT calls) | 29: Opus 13, GPT 16 | Opus 217 k, GPT 186 k |
| Cross step (hoffman1993: 2 finalists, 3 shared cases, Docker off) | 2: one X5 critique per finalist | 32 k; 36 s |
| A3 with Opus inside OpenEvolve (toyknap, 2 iterations) | 2 | 26 k |

Claude counted 1.3 to 2.3 times the prompt tokens GPT counted for the same A5 prompts, and Opus answered
faster (A5: 136 s against 224 s for the same six calls on toyknap). Estimate for one portal problem with the
default `[budget]` and both tracks: about 33 calls per track (the single-track profile plus about 2
literature and 3 to 5 A6 calls), so about 68 to 70 calls per problem, 34 or so per provider; about 0.8 M GPT
tokens and 1.1 to 1.6 M Claude tokens, 2.0 to 2.4 M in all; the cross step adds 2 to 4 calls. The call caps
bound it at 2 x 138 + 2 x 6 = 288 calls. The eight portal problems would take about 270 Opus calls and 9 to 13 M
Claude tokens. Wall clock per problem is unchanged (the tracks run in parallel), but each problem needs twice
the CPU, so the same `--concurrency` finishes about half as many problems at a time.

## Paired runs (amendment P1·4, `fora/paired.py`)

The amendment's section 2 ("Improve two starting solvers in each model track") as built. `python -m fora.run
--paired SLUG ...` runs it; nothing changes without `--paired`. It builds on P0·1 (`fora/selection.py`), P0·2
(`fora/registry.py`, `fora/release.py`, `fora/submission.py`) and P0·3 (`fora/suites.py`, C5 bound to one winner).

| Step | Code | Rule |
|---|---|---|
| The pair | `fora.toml [paired]` (`opus`, `gpt`, `tracks`), `config.paired_models`, `config.paired_experiment` | Track `opus-author`: Opus 5.5 answers every author role (A1-A4, A6, literature) and the audit; `gpt-6.3-astra` is A5. Track `gpt-author`: the reverse. One model per list, so no fallback can happen inside a run; an unavailable model fails its calls and its reviews hold. `gpt-6.3-sol` has no route on the proxy (checked 20 December); another model or pairing gets another experiment id and is a separate experiment. `tracks.cross_reviewer = "opposite"` is set for every paired process |
| Answered models | `fora.llm` (`answered` in every call record), `tracks.binding_models` | Bindings record the model id the endpoint says answered, so an alias or a server-side fallback is visible |
| Pin | `paired.pin_incumbent` -> `pin.json`, `pinned/` (read-only) | The registry's eligible incumbent: exact bytes, SHA-256, registry token. Recovery: the recorded candidate, reviewed formulation and A4 module are recomposed with each loader version (`engine.LOADERS`; releases before commit 78ce7e5 carry `legacy-1`, later ones before the compact serialization `legacy-2`) until the pinned bytes are reproduced. Before the pin, `registry.requalify_at_pin` recomposes every recorded solver whose failure was an answer over the 16 MiB limit under a spaced loader into a NEW candidate awaiting qualification (`pin.json` "requalified"; reviewer P0), which the budget's rotation then offers to the common comparison. A solver body that already holds a `__main__` block is never composed again. No editable source (or no exact reproduction): a replay control only after qualification (`release.recheck`: public cases and the registry's regression suite; a confirmed failure suspends the hash WITH its exact failed cases, issue 21: one `failed_by` per failed case with its canonical input, checker version and captured detail; the outputs and logs stay in `pinned/qualification/`, the details in `pin.json`). The original is never modified |
| Protocol (issue 14) | `paired.freeze_protocol` -> `protocol.json` (read-only, at launch), `config.protocol_digest`, `config.code_revision`, `paired.apply_protocol` | The resolved evaluation protocol: the selection policy (weights, thresholds, minimum case counts, repeat schedule, retries, screen), the suite minimums and fresh-draw knobs, the reviewer and audit settings (experiment, pair, cross reviewer and calls, audit mode and calls), the resource limits (time limits, workers, Docker and its caps, the engine's memory, output, file, checker and host-sleep limits), release and fallback settings, the problem's whole registry key (specification, checker and environment digests and the key id; protocol version 2) and the code revision (sha256 over `fora/**/*.py`; the git commit for information), with its digest (also in `budget.json`). Finalize reads the launch metadata first (`pin.json`, `budget.json`) and authenticates the protocol (`paired.load_protocol`): when `budget.json` records a digest, `protocol.json` must be readable, a JSON object of a known version, and its recomputed digest must equal both its own recorded digest and the launch record's; a missing, malformed or unversioned file, or a rewritten one (a threshold changed with a stale digest, or a self-consistent file that is not the one launched), holds before anything is opened, with the reasons (`paired.json` `protocol.integrity`). The registry key of `pin.json` must also be the key now. Otherwise finalize lays the saved settings over its own `--set` items and reports every difference since launch (`paired.json` `protocol`: an unrelated local edit uses the saved setting and is listed); when the code or the problem's key changed (a changed or removed checker, another image description: nothing can restore them) it holds before anything is opened, with the difference report. Only a run whose launch record names no protocol digest and that has no `protocol.json` (prepared before freezing existed) finalizes with the current settings, flagged `frozen: false` (issue 14) |
| One budget | `paired.declare_budget` -> `budget.json` (read-only) | `compute_minutes` for both tracks (in parallel) and both starting points. Before any search: reserve = max(`final_minutes`, the estimate of the common comparison of the planned contenders on both tracks' scored suites and the gates with the registry's required regressions, the repeats, retries (`[selection] retries` x 25% of the rows), C5 natively and with Docker replay of every required regression); the per-case cost is the limit, or 3 x the incumbent's slowest public run when that is smaller (the pessimistic model, `paired.final_estimate`). Calibration (`paired.calibrate`, `CALIBRATION_RULE`; review of 22 December: the plans reserved 7496-8349 s of 12000 s, the final steps used 711-1143 s, and A3/A4 never ran): with measured finalize steps of the same problem under the same registry key and time limits (the sibling runs' `final/paired.json`, the `[paired] calibration_runs` most recent ones whose comparison measured a contender; a record with a `timing` block gives its setup, comparison and C5 seconds, an older one its whole final step as the comparison), the estimate is `calibration_factor` (1.5) x (setup + contenders x the largest measured seconds per contender case run x the largest case-run count + the largest measured C5), plus the model's C5 and review allowance while no C5 was ever measured, never above the pessimistic model; nothing measured: the pessimistic model alone. `budget.json` records the contender counts, the admitted historical hashes, the plan, the declared reduction and admission rules, `calibration` (used or why not, the sources with their per-contender seconds, the factor, the skipped runs with their reasons) and `tracks_window_s`, the window the tracks get. Replay on the records of 22 December (the next run of each problem, its own plan shape, `[paired] plan_historical` = 1: four nominee slots, the control and the rotation's first historical version, the rest admitted at finalize from spare time): reserve / window Bodur 4906 / 7094 s (was 7496 / 4504), Fischetti 5701 / 6299 s (7496 / 4504), Nagy 5260 / 6740 s (7496 / 4504), StockSim 4604 / 7396 s (8349 / 3651), Barnhart 3338 / 8662 s (8349 / 3651). The tracks get an absolute deadline (`[run] deadline_at`) = start + budget - reserve, where start is when the problem's tracks start: `fora.run --paired` declares the budget then (both tracks start together on free slots), not at launch, so a problem queued behind others keeps its whole window; calls per track = `calls_per_track` x `[budget] calls` |
| Budget plan (issue 13) | `paired.starting_points`, `paired.plan_budget`, `paired.rotation_order`, `paired.note_rotation`, `budget.json` `plan` / `hold`, `<registry>/<slug>/<key id>/deferred.json` | Fixed before dispatch, counting only what can run: each track's real starting points (no incumbent or a suspended pin: the fresh start only, and the tracks do not develop a suspended pin's copy, `_Run.paired_parents`; a pin without editable source adds a line only through A2's migration, `[paired] migrate`) and an ELIGIBLE control (never a suspended pin; one without editable source only when it qualified). Without an eligible control the `[fallback] reserve_minutes` is reserved on top. The tracks must keep at least `[paired] dev_min_minutes` (default 60) and a positive window: the historical batch (every eligible, qualified and awaiting archived hash, `registry.contenders(..., awaiting=True)`) is capped at `[paired] plan_historical` (default 1: the plan reserves only that guaranteed batch, the rotation's first, so the rotation progresses even without spare time at finalize; the tracks get the time the others would take, and finalize admits them from spare time, `paired.ADMISSION_RULE`) and is reduced first, by a deterministic rotation (least recently compared first; among never-compared ones the longest-deferred first; ties in the registry's listing order: the most recently eligible first, then qualified, then awaiting archived ones), then the reserved nominee slots down to one per author track (the tracks still develop every line; finalize's declared rule drops the extra nominees); the control is never dropped. Hashes left out are recorded in the key's `deferred.json` (written under the key's lock; `deferred`: sha256, reason, run `<slug>/<run id>`, time, since; `compared`: the last comparison that measured each hash) and taken first by the next run. Replay of the StockSim plan of 21 December (200 min, 60 s limit; the pessimistic model, no cap): 10 contenders left -17.7 min, 9 1.9, 8 21.6, 7 41.2, 6 60.9; with the 60-minute minimum the plan keeps the four nominees, the control and one historical version and defers four. When even the minimum plan does not fit, the budget HOLDS: `budget.json` `hold` (why, the minimum plan, window 0), no track phase is launched (`run_all` records "held"), finalize records the hold (`paired.json`, `final/state.json` `budget_hold`) without opening anything; the eligible incumbent stays, and with none the guaranteed chain runs at the problem level (`paired.held_budget` -> `coordinator.rescue_phase`, decision 3). A phase whose tracks' window has already ended is never launched ("expired") |
| Fresh solver | the ordinary baseline phase in each track; `_Run.fresh_build_boundary` | A1/A2 complete C0-C2 without seeing the incumbent (nothing of it reaches A1, A2 or memory reads of the same problem); C5 is deferred (`_Run.release` returns "deferred": C5 verifies only the paired run's one winner). While the incumbent line is expected primary (line schedule below), C0 and the A2 build with its C1/C2 loops stop at the fresh line's boundary (A5's kit, the suites and A6's TRAIN are never bounded); C0 is left to the deadline only when the incumbent line needs the track's reviewed formulation (a migration, or a copy without its pinned formulation). No in-track guaranteed chain runs in such a track (`[fallback]` reserve not kept): the pinned eligible incumbent is the problem's solver |
| Line schedule (22 December) | `fora/track_lines.py` (rule `incumbent-first/1`), `_Run.schedule`, `declare_lines`, `line_window`, `repair_fresh`, `fora.toml [paired] search_min_minutes`, `fresh_share` | Measured 22 December (nagy2015, barnhart2000, stocksim2026, bodur2017, fischetti1998): nearly every line got 0 s and 0 calls for A3/A4 (recorded windows down to -2400 s): the fresh build took the window, then the even split reserved both lines' comparisons. The rule: (1) the incumbent line is PRIMARY whenever its parent is usable (the eligible pin recovered or migrated, runnable, passing its blocking regression check, which now runs before the fresh repair); otherwise the fresh line, as before; order incumbent, fresh. (2) Every line with a usable parent is guaranteed `search_min_minutes` (default 15) for A3/A4; its claim = references + that window + its nomination reserve. While the incumbent is expected primary the fresh build stops at deadline - (audit allowance 300 s + A6's loop at `[data.adversary] minutes` per starting solver + both blocking checks [+ a migration's C2] + the incumbent's claim + the fresh line's own claim): a baseline verified by then is handed off, otherwise the fresh line ends without a parent (and when the incumbent copy then proves unusable in the improve phase, the fresh line becomes primary and its build resumes there, `_Run.resume_fresh_build`, bounded by the deadline only); a secondary fresh line repairs at its turn (after the incumbent line) and stops where its own claim begins. A primary line's own build, recovery, repair and check run to the deadline. (3) At a line's turn, after its references: its nomination reserve (B, the finalists and, only when A4 applies to the parent, C and HC), its protected window, then each later line's claim with its own protected window when it fits (else nothing is held), the rest split incumbent `1 - fresh_share`, fresh `fresh_share` (default 0.3); A3/A4 iterations the same way (16/10 -> 12/7 and 4/3), A3/A4 calls left likewise (40 -> 28, the rest to the fresh line); unused time and calls pass to the next line; a line alone takes everything. (4) The settings are fixed in state `paired.schedule` at the track's first phase; each line's `budget` records its role, share, protected window, what it held for later lines, `spare_s` and `short_s`; a line without a parent records why it ended (with the build boundary); logs: `schedule: fresh build bounded`, `schedule: line window`, `search: window`, and a skipped search says why. Planner hook: `track_lines.protected_minimum_s` (search_min x lines), not yet used by `paired.plan_budget` |
| Incumbent copy | `_Run.paired_parents`, `migrate_incumbent`, `a2.migrate` | The pin's recovered candidate (the parent of the incumbent line, with its own recovered formulation). A legacy release without editable source: A2 migrates it into a NEW candidate (role `a2:migrate`, origin "A2 (migration)"), which must pass C2; otherwise the line has no parent and the pinned bytes are the control only. No incumbent: the track develops its fresh solver only |
| A6 probes both | `_Run.probe_parents` | A6's TRAIN set (baseline phase) is reused; its adversarial loop runs against each starting solver in turn (and against the pinned bytes when they are a replay control only); defeats and twins are TRAIN; feasibility defeats become blocking regression cases. The pinned bytes failing one are suspended (`check_incumbent_line`, first: it decides the primary line); a failing copy is not evolved; the fresh line goes through the failure-driven repair (before the lines when it is primary, at its turn when it is secondary) |
| Evolve each parent | `_Run.develop_line`, `searches(tag=)` | Per line: the parent's references on development cases, A3 and A4 in `evolution/<line>/` and `research/<line>/` (own populations and seeds), the line's share of the iterations, of the A3/A4 calls and of the window under the line schedule above (its protected window first, the later lines' claims held, the rest by share); a line's unused share passes to the next; A4's share moves to A3 when A4 is not applicable. Every share, protection, hold, use and reassignment is recorded in the line's `budget` |
| B/H/C/HC within each parent | `_Run.nominate` | On DEVELOPMENT cases only (public, TRAIN, tiny, regression; the sealed C2 set as a gate), never a validation case: gates first (`selection.gates`), then the development score against the parent's own objectives; a variant must beat B by more than `min_gain`; the best (then the next) gets A5's C3 (C4 with a new module); the first PASS is the line's nominee. Without one: B when it already carries this run's independent review (the fresh baseline's C2, a migration's C2); the copy recomposed with a newer loader is a new artifact and gets its own C3; the copy that reproduces the pinned bytes IS the control. Every skipped, blocked, rejected or unchosen variant keeps its reason (state `paired.lines.<line>.variants`) |
| Independent reviews | `_Run.independence`, `_Run.review(artifact=)` | In a paired track a PASS becomes HOLD when no reviewer model answered (a missing review), a model outside the pinned pair answered, or the reviewer shares the authors' model family (self-review through an alias or a fallback). Bindings carry the artifact SHA-256, parent, origin, `independent` and the experiment. The release approval (C5A) of the one winner is judged on the identities that actually answered (issue 23, `review_status`): a winner whose authors cannot be named holds; the configured author models never stand in |
| Audit of A5's tests | `fora/agents/a5_audit.py`, `_Run.test_audit` | A fresh context of the model opposite A5 (role `audit`) reads the specification, A5's invariants, verifier and tiny cases with their expectations (nothing from an author or a sealed set). A finding is confirmed only when reproduced against the published checker (the checker and A5's verifier disagree on the auditor's witness, or the checker accepts a tiny-case solution better than A5's expected optimum); others are hypotheses. `[paired] audit = "hold"` (the default, the user's decision): a confirmed defect, or a missing or non-independent audit, holds the track's nominees UNTIL A5's tests are corrected (`a5_audit.correct`, `_Run.test_audit`): a refuted tiny-case expectation is corrected from the checker's own verdict (no model call: the claimed optimum becomes unknown, `best_known` keeps the checker's value); a verifier defect goes back to the track's A5 once (role `a5:audit`), and its corrected verifier is adopted only if it agrees with the published checker on every confirmed witness and every enumerated tiny solution; then every confirmed finding is reproduced again against the corrected kit, and the hold lifts (`audit.decision` PASS, `corrected`) only when none still reproduces. The corrected kit is used from then on (the nominee C3/C4 reviews run after the audit; a fresh baseline's C2 ran before it, with the published checker judging every run). `"hold-missing"`: only a missing audit holds; confirmed defects travel with each nominee (`tests_audit`). `"record"`: never holds. The smoke run below (under "hold") held both nominees of a track over a 1e-6 tolerance at capacity 10^6 before the correction step existed |
| Close the track | `_Run.close_track` | `state.json` `paired`: the lines, at most one nominee per starting point with its review binding and development evidence, calls declared and used. Status `closed` |
| Shortlist | `paired.finalize`, `check_nominee` | After both tracks closed: each nominee's bytes recomposed and hashed, its review PASS and bound to these bytes, independent (re-checked), of this experiment, its track's audit, its module admitted; failures are held with the reasons. Deduplicated by exact SHA-256; a nominee equal to the pinned bytes is the control; the unchanged incumbent joins once as the control (eligible, and qualified when it is a replay control) |
| Time check | `paired.finalize`, `paired.final_need` | What the comparison and C5 need now (the same cost model: the contenders' measured development times, the historical versions' recorded public times, the actual cases, repeats, retries, C5 with Docker; calibrated as the reserve was when `budget.json` declares a calibration: the factor x contenders x measured seconds per case run x the ACTUAL case runs, plus C5, never above the model; `time_check` `calibrated`, `pessimistic_need_s`, `case_runs`; when the pinned incumbent was suspended during the run, the one non-competing reference run of it on the scored cases, with the same repeats and retries, is counted too: `paired.REFERENCE_RULE`, `final_need(reference_cases=)`, `time_check` `reference`) against the time left, reduced by the rule declared at launch BEFORE any validation case runs: the nominee with the smallest development gain leaves first, down to one; then the historical versions, the longest-eligible first; never the control; cases are never dropped. Admission (`paired.ADMISSION_RULE`, declared in `budget.json` `admission_rule`; reviewer P0 of 22 December: Nagy needed 2375 s with 7374 s left and still left both deferred versions out): when the planned shortlist fits without any reduction, the unused nominee slots and spare time go to the historical versions the plan deferred BEFORE any validation case runs, in rotation order (the key's `deferred.json`), one at a time, each only while the need including it fits the time left (minus the `[fallback]` reserve without an eligible control); the first that does not fit ends the admissions; an admitted version joins exactly as a planned one (same `hist/` or `arch/` label, gates, qualification, rotation stamp, republication; `time_check` `admitted`, `admission` with the slots, spare seconds, order and where it stopped). Every other historical hash is listed `deferred` (never run, with the reason it was not admitted) and, like a version the rule drops or a comparison held for time, carried forward in `deferred.json`; only the versions the decision actually measured (`paired.measured_by`: a measured row in some attempt) are stamped `compared` (`paired.json` `rotation`); one it did not measure, e.g. when the comparison held for too few referenced validation cases before anything ran, is deferred with that reason and taken first next run. When the control and one challenger still do not fit, the comparison is HELD (nothing runs, its suites stay unopened). The guaranteed fallback chain is separate: with no eligible incumbent its `[fallback] reserve_minutes` is kept out of the comparison's time, and a held first run still designates a fallback (`paired.json` `time_check`) |
| Common comparison | `selection.head_to_head` in `final/` (plus every eligible historical version and qualified archived candidate of the registry, `registry.contenders`, `hist/<sha12>`, deduplicated by hash; a winning one goes through C5 on its exact bytes and is re-published, `paired._republish`; `paired.json` `historical`) | The ordinary and adversarial suites both tracks' A5 froze before search (`Store.available`; a used or missing one is drawn fresh from that track's A5 generator, no model call) are opened here for the first time; gates: public, both kits' tiny cases and the ONE required regression list (issue 07: both kits' regression cases and the registry's suite by canonical content, each input once; the same object then goes to C5 and to the automatic rollback). The control is the incumbent (none: the no-incumbent rule). The decision is recorded (kind `paired`); its suites retire with it; failures on them are disclosed only after it |
| Suspended incumbent as reference | `paired.finalize` step 5b, `selection.reference_profile`, `selection.against_reference`, `paired.quality_note` | Measure before replacing: when the pinned incumbent was suspended during the run (at its pin qualification, by a track, or by the comparison itself), the no-incumbent rule adopts the winner without claiming an improvement. Its pinned bytes are then measured as a NON-COMPETING reference (`paired.json` `reference`, name `reference`) on the comparison's scored cases only (never a gate subject), under the decision's repeat schedule, seeds and retries, in a measurement of its own, so the contenders' attempts, gates and ranking are exactly the comparison's; it can never win or be released. A control the comparison itself suspended was measured with the contenders: its profile is the reference. It runs only when the time left holds it beside C5 and the `[fallback]` reserve (else `skipped` with the reason). Each contender is set against it with `judge()`'s gain, noise and required margin; `decision.reference` holds the winner's V, Q and A against it, and a winner worse on ordinary validation by more than the required margin (max(`min_gain`, ordinary noise)) gets `decision.quality_regression` with the numbers. FLAGGED, never blocked (the suspended solver fails a blocking case): the note (marker `quality_regression`) goes into the registry's publication or fallback `why`, the manifest row `quality_regression` and manifest `quality_regressions`, and `fora.submission build` prints a `!!!` line for the problem. StockSim, 22 December: the replacement scored worse on the hidden instances than the suspended solver, which failed only one very large adversarial case (an answer over the 16 MiB limit) |
| C5 and publication | `paired._c5` -> `_Run.release` | C5 of the one winner under its track's model map (its A5, the model opposite its authors), a fresh final suite bound to it, Docker replay; the nominee's in-track review travels with the bytes into the registry record. Published only when the registry token is still the pinned one, advanced only by the experiment's own updates: the comparison's suspension of a failing control and its archived settlements, and a track of THIS run that suspended the pinned incumbent, with its witnesses (`paired.experiment_actors`: the actor is exactly `coordinator <slug>/<run id>/<track>`, the pinned hash is suspended in the registry and the track's own state.json records the suspension in the shared registry). Any other change holds it: a new comparison is required. The regression rows such a track added are faced by the winner before release: the comparison's gates ran them (`paired.json` `token.regressions.in_comparison`), else C5's required list, refreshed from the registry with the comparison's ids kept (`c5_only`; `paired.experiment_coverage`); a row in neither holds the release. StockSim, 22 December: the Opus track's genuine suspension of 14e906614129 had held the winner O/fresh before C5; replayed read-only, the token now advances to the comparison's own `5:-` |
| Accounting | `paired.account` -> `paired.json` `budget`; `paired.timing_record` -> `paired.json` `timing` | Calls declared, used and unused per role and track; each line's window, role, share, protected window, held claims, use and reassignments (`line_budgets`) and the track's schedule (`schedule`: rule, settings, primary line, fresh-build boundary); A3's spare given to selection; the tracks' unused time; the final step's use of the reserve. `timing` (version 1): the registry key id, limits, workers, Docker, the contenders measured, the case runs per contender, and the seconds of the setup (start to the end of the time check), the comparison (to the decision record), the rest and C5 (when it ran): the calibration source of the problem's next plans |

Measured live (20 December 2026, toyknap fixture, Docker off, small caps; `runs/toyknap/smoke-p14/`): the scratch
registry's incumbent was an earlier worktree's v1, released before commit 78ce7e5; the pin recovered it byte for byte
with the `legacy-1` loader and qualified it. Both tracks closed in 6 and 9 minutes: per track A1 2, A6 2, A2 1, A3 2
(one per starting point), audit 1, A5 9 (verifier, tiny, stress, two suite generators, C0, C1, C2, one C3 of the
incumbent copy recomposed with the current loader) = 17 calls; 34 in all, 17 Opus and 17 `gpt-6.3-astra`, every
answered id equal to the requested one. A3 found nothing better than either parent in one iteration each, so each
line nominated its unchanged starting point. The GPT auditor confirmed two defects in the Opus A5's verifier (a 1e-6
tolerance accepting an overweight selection at capacity 10^6; floats losing exactness on 2^53-sized weights), both
reproduced against the published checker; under the then-default "hold" both `gpt-author` nominees were held. The
comparison (control, O/incumbent, O/fresh on 8 ordinary and 6 adversarial cases from both tracks' A5 suites, frozen
before search) kept v1 (gains below `min_gain`); C5 did not run (no winner). A second finalize under "hold-missing"
on freshly drawn suites (no model call) held nothing, deduplicated G/incumbent (the same bytes as O/incumbent), and
kept v1 again. The reserve (998 s, the full-limit estimate) was 1.3% used.

Cost of a full paired run per portal problem with the default `[budget]`: per track about 50 to 65 calls (A3 about 16
over both starting points, A5 12 to 25, A6 6 to 8 with its rounds against both parents, A1 and the literature stage 3
to 5, A2 2 to 6, the audit 1, A4 up to 14 where it applies); about 100 to 130 per problem, of which Opus about 45 to 65
(its author side in `opus-author` plus A5 in `gpt-author`, plus the final C5 review when a `gpt-author` nominee wins).
The caps bound it at 2 x 146 + 6 = 298 calls, at most about 152 of them Opus.

Acceptance tests: `tests/test_paired.py` (both parents in both tracks, one unchanged control, opposite-model reviews,
one shared budget, the time-short reduction, a first run without a parent, an import without editable source with
and without migration, the legacy-loader recovery, no fallback, self-review through an alias or a fallback, the
shortlist checks, the audit against the real checker).

## Release path (issues 01, 07, 08, 10, 17 and 18 of the issue register)

| Part | Code | Rule |
|---|---|---|
| Checks apart from approval (01) | `a5.review_release` (record `C5`, binding `deterministic`), `a5.approve_release` (role `a5:release`, record `C5A`), `_Run.approve`, `_Run.review` | The checks make no model call and are never an approval. After they pass, this context's A5 (in a track or a paired run: the model opposite the authors) is asked to approve the exact bytes; its reply must name their full SHA-256 and their parent: exactly the package's parent, or an explicit `"parent": null` for a root package (issue 23: an omitted parent, or null for a package that has one, or another parent, is not bound). The binding records hash, parent, authors, reviewer, environment (registry key) and replay evidence (native and Docker report digests, final suite, required list, the checks' record). Only the model that answered the approval call is the reviewer: an audit or dispute call during the checks never counts. Missing, unparsable, other-bytes or other-parent approval: HOLD in every mode; same-family or non-independent approval: HOLD in a paired run (elsewhere see the next row) |
| Review status (23) | `review_status`, `independent_required`, `_Run.review`, `_Run.approval_label`, `_Run.provenance`, `submission.provenance_of`, `[release] independent_review` | Every release approval binding, in every run mode, carries `review_status` from the identities that actually answered (the configured models never stand in): `independent` (a reviewer model answered the approval call, the authors' models are recorded, no shared model family, bound to the full SHA-256 and the parent), `same-family` (a self-review, also through an alias or a fallback) or `unverified` (no answered reviewer, no recorded author models, or not bound); with `independent` (bool) and `not_independent` (why). It is recorded in the C5 record (`approval.review_status`, `state.json` `releases` and `release`), the registry record's `info.provenance.review_status` and every manifest's lineage (flag "NOT independently verified" unless `independent`). A paired run requires `independent` for every winner, historical ones included (`paired._republish` picks the track whose A5 is of the other family; a paired winner whose authors cannot be named holds). Elsewhere `[release] independent_review`: `label` (default) keeps single-model development available: a non-independent release is published labelled, never presented as independently verified and never in place of an independently verified incumbent (held); `require` holds it like a paired run, and a historical winner whose context has no A5 of another family than its authors holds before C5. The cross step binds the approval to its finalist's track author calls |
| Authorship (01) | `recorded_authors`, `paired.nominee_authors`, `paired._republish` | A paired winner's authors come from its nominee binding and its track's author calls; a historical winner's from the review bindings kept with its registry record (else its run's author calls). The reviewing track is the one whose A5 is of the other family. Authorship that cannot be established, or no opposite reviewer in the pair, holds before C5 |
| One required regression list (07) | `fora/required.py` (`build`; `required_regressions`, `_Run.required_set`, `_Run.required_base`) | Built from this run's kit, the other track's kit (paired) and the registry's suite; deduplicated by canonical input content (an identical input under another name runs once, keeping the strongest expectation); unique ids (a same-name case with other content is suffixed with its content hash, so both run). Name collisions are resolved ONCE: the paired comparison builds the list (`paired.json` `evidence.required_regressions`: ids, contents, sources, `digest`, `inputs_digest`) and passes the same object (`required_base`: its ids kept, only inputs the registry gained since are appended) to C5 natively and in Docker (`_c5`, `historical_release`) and to the automatic rollback (`paired.finalize` assigns both kits to its `_Run`, which it used to leave empty). `release.recheck(required=)` runs exactly that list; without it, it builds one from `extra` and the registry by content (never by name: a kit case named like a registry input still runs) and reports the input digests it executed (`inputs`). Unreadable inputs, registry rows without files, missing expected results and incomplete registry evidence (below) hold |
| Sealed regression evidence (07) | `registry.regression_evidence`, `regression-seal.json`, `registry.seal_regressions` | The index `regression/cases.json` no longer defaults to an empty list anywhere it decides anything. Its SEAL, stored beside `regression/` (not inside it), holds the count and digest of every required input, witness and checker version (one entry per canonical input); every addition updates it and it never shrinks. States: `verified`, `empty` (no seal, no index, no trace of an addition: a first run), `needs-backfill` (an index written before the seal), `missing`, `corrupt`, `inconsistent` (a sealed case absent or changed, or, unsealed, a case the history recorded as added). Anything but verified or empty HOLDS: the required list (C5, the paired comparison's record), `release.recheck` (pin qualification, rollbacks: nothing runs), `registry.rollback` and `registry.qualify` (refused whatever the recheck says), `settle_archived`. `view()["regression"]` is the number required (the larger of seal, index and recorded additions), never 0 for a damaged index. A later addition moves a damaged index aside (`cases.json.damaged-<ms>`) instead of overwriting it. Existing registries: `python -m fora.registry seal-regressions [SLUG ...] --dry-run`, then without `--dry-run` (idempotent; refuses an index whose rows lack an input or witness, or that lost a case the history recorded). `[registry] unsealed_regressions = "accept"` lets an unsealed index through (default `"hold"`) |
| Regressions in development kits (18) | `_Run.merge_regressions` (preparation in `_baseline_body`, before suites are frozen; resume at the start of `_baseline_body` and `improve_phase`) | The registry's regression cases of the current key (readable input and witness: verified, and disclosed since they are shared) join the development kit before C1, local cases kept first, deduplicated by canonical content through the one required list (an input already in the kit, tiny or public is not repeated; a name taken by other content is suffixed); `expected["disclosed"]` names the registry row. C1, C2, the migration's C2, the incumbent check and the repair loop then run them, and a failure is routed by the existing C1/C2 routing (A1 a formulation defect, A2 an implementation defect, `enforce_blocking` for a known-feasible case), fresh starts with no incumbent included. `set_kit` registers them in the suite store as `regression`, so `Store.freeze`, `available` and `honest` keep them out of every validation and final suite; sealed cases are never touched or named. state.json `registry_regressions` records each merge (a resume merges nothing twice) |
| Comparison token (08) | `own_update_token`, `registry_changes`, `_Run.pinned_token`, `paired.finalize` step 6, `_Run.compare`/`promote`, `tracks.cross`, `_Run.contest`/`publish`, `_Run.fallback`, `release.rollback(token=)`, `_Run.comparison_required` | Every registry write carries the token its operation saw BEFORE its comparison or replay: the paired pin's, the improve comparison's (`compared_token`), the cross comparison's, the release contest's, the first-release qualification's, and the automatic rollback's (read with the empty incumbent before any recheck; `release.rollback` with a `problem` refuses a call without one and never reads it after the replay, so do the `fora.release` CLI rollbacks). The token advances only by the operation's OWN changes, recognised under the key's lock (its actor and hash: its suspension of its incumbent or of a failing rollback target, its archived settlements; for a paired finalize also the suspension of the pinned incumbent and its witnesses by a verified track of the same run, `own_update_token(experiment=)`, listed apart in `experiment` / `experiment_regressions`); it is never reread. Any other change (a new eligible solver, a regression witness, a publication), even with the same incumbent hash and even beside the operation's own suspension, holds the new winner, the historical winner and the rollback alike, with no retry against the newer state: the newer decision stays and state.json `comparisons_required` records the operation, hashes, tokens and foreign events (a new comparison is required on fresh suites). The winner's bytes and evidence stay recorded, never eligible. An uncontested own suspension proceeds. The guaranteed chain may still roll back afterwards as its own rechecked operation. Tests: `tests/test_trust_writes.py` |
| First releases (10) | `_Run.first_release`, `qualifying_decision`, `qualify` | With no eligible incumbent, publication needs a recorded comparison that ranked these bytes qualified (paired, cross, promotion, a historical winner's comparison) with the configured minimum of referenced ordinary and adversarial cases, else a fresh qualification on separately drawn suites (own seed blocks; the suites frozen before search stay for their comparison). Unqualified: recorded, never eligible, and the guaranteed chain designates a flagged fallback. Qualified: the claim records absolute Q, V, A and no gain |
| Lineage (17) | `_Run.provenance`, `_Run.generated_in`, `registry.publish(publication=)`, `registry.publication`, `submission.provenance_of`, `submission.verify` | Each record's `info.provenance`: generating commit, code digest, run and PHASE, run mode, comparison-protocol digest (a paired run's frozen `protocol.json`), review identities, qualification. The generating phase is the one that first recorded the candidate (`state.json` `born`, written by `_Run.entry`), so a solver made after a revision change between baseline and improve carries the improve revision. Original bytes and their record stay immutable: every publication appends its own uniquely identified record `<record>/publications/<id>/` with the full info, evidence (C5, native and Docker replay, comparison, qualification), reviews and parent of THAT publication, named by the eligibility entry and the `publish` history event; a later attempt on the same bytes that publishes nothing is kept as a `recorded` publication record and never replaces it. The manifest row names the authorizing publication (`publication`, with `restored_by` after a rollback and any `later_attempts`), takes its gates, reviews and release fields from it and keeps the original generation (`generation`: run, origin, source, authorship; the generating fields of `provenance`). The packaging commit stays apart; `verify` rechecks lineage, fallback flags and every full SHA-256. Records made earlier are flagged "provenance unknown", never guessed |

## Always a solver (decision 3, `fora/fallback.py`)

The user's decision: the agent must always give a solver. No problem ever ends unresolved, and no problem is ever
missing from a submission package. This replaces the amendment's "report unresolved" outcomes (sections 4 and 5) and
the submission builder's refusal of problems with no eligible entry.

| Step | Code | Rule |
|---|---|---|
| 1. Normal | `registry.view()["incumbent"]`, a comparison winner that passed C5 | the eligible incumbent, or the selected winner, published through the registry |
| 2. Nothing eligible | `_Run.ensure_solver` at the end of every phase (`needs_solver`), `_Run.rescue`, `selection.head_to_head` outcome `fallback`, `_Run.chain` (cross step, paired finalize) | first a rechecked rollback to an earlier eligible release (`_Run.fallback`); else the best AVAILABLE solver: this run's incumbent, baseline, verified, held and runnable candidates (`state.json` `candidates`), every record of the registry's key (suspended ones too), every contender of the decision; every solver the designation compares is measured under IDENTICAL conditions (the same public cases, the same regression cases: the kit's known-feasible ones and the registry's suite, or with other kits to answer to, a paired finalize, the ONE required list less the known-infeasible cases; the same fresh frozen validation suites when the time left holds them for the whole shortlist; the same limits and retries; the same Docker replay of the leaders, each solver at most once), never rows measured in different places mixed in one ranking. The ranking stays open while the chain adds solvers (`_Run.fallback_evidence`, `fallback_measure`, `fallback_docker`, `fallback_ranking`): A2's constructions run on the very cases the pool ran, and it is closed once, one decision over every row. A decision's own fallback ranking stands in only when it covers the whole pool (then with the leaders' Docker replay); otherwise the whole pool, the decision's contenders included, is measured again together (`_Run.chain`; Wang, 22 December: only an archived contender with 4 blocking failures had been ranked, never the tracks' fallbacks with 2). Ranked by `fallback.rank`: (1) passes every public case natively and in Docker (the leaders' public cases are replayed in the image when it answers; unknown ranks between pass and fail), (2) fewest blocking feasibility failures, (3) Q on the validation suites, then worst case and margin. The best is designated (`registry.set_fallback`, `state.json` `fallback`) with tier `fallback`, its unresolved failures listed, flagged in every manifest. Suspension still removes a hash from eligibility and normal ranking; the fallback tier only makes sure something is submitted |
| 3. Nothing passes the public cases | `_Run.rescue`, `_Run.construct`, `a2.construct` (`a2_prompts.construction_messages`, role `a2:construct`) | the coordinator keeps working until its deadline, and at least `[fallback] reserve_minutes` from when the chain starts (development stops that much earlier while there is no verified incumbent, `dev_deadline`): A2 writes the simplest constraint-respecting feasible construction from the reviewed formulation under the feasibility-first contract (A1 formulates first when no reviewed formulation exists), repaired with its failing public cases, within `[fallback] calls` extra A2 calls; each one is measured and ranked with the others |
| 4. Last resort | `_Run.designate` | the best candidate even though a public case fails: tier `last-resort`, flagged loudly (state, registry, manifest, console). A missing answer scores 0 for certain |
| Status | `_Run.final_status` | `released`, `fallback`, `last-resort`, `rolled-back`, `verified` or `no-solver` (only when no model produced runnable code before the deadline); never `unresolved`. `state.json` `unresolved` lists the open issues the solver carries |
| Watchdog | `run._mark_killed`, `run.run_phase`, `coordinator.rescue_phase` (`--phase rescue`) | a killed phase is recorded (`kills`); with no solver in place the run is `rescue-pending` and the rescue phase (the chain alone) runs at once in a fresh process. A user interrupt (Ctrl+C) is not a watchdog kill: the run is marked `interrupted` and nothing follows ("Interrupts" above) |
| Tracks and paired runs | `tracks._ensure_solver`, `paired.finalize` step 6b | inside a track the chain is track-local (`state.json` `fallback`, no registry change); the cross step and the paired finalize run the chain over every contender, every track's candidates and the registry's records whenever the registry has no eligible incumbent afterwards (no finalist, nothing qualified, a C5 failure, a suspended control), all of them measured together on the same cases; the paired finalize draws fresh validation suites for it from the tracks' A5 generators (`paired.fallback_suites`, no model call, only when the ranking's time check holds them) and uses the comparison's required regression list. A contender flagged `quality_regression` carries the note into the designation when chosen |
| Submission | `fora.submission.choose` | incumbent; else the designation; else `fallback.rank_records` over the recorded evidence of every record of the problem (any key); refusals only for changed, stale or tampered bytes and a problem with no recorded bytes at all |
| Distinct failure counts (issue 21) | `fallback.record_row`, `distinct_failures`, `matched`, `rank_records`, `row_of`, `registry._add_regression` / `failures`, `paired.pin_incumbent`, `coordinator._Run.fallback` and the post-release check, `failures.witnesses`; migration `python -m fora.fallback backfill-failures` | Criterion 2 counts DISTINCT confirmed failures, one per (solver SHA-256, checker version, canonical input): on the key's current regression rows for recorded evidence, by input content in a run (a kit case and a registry case with the same content count once). Replaying a failure, or recording it under another name or key order, adds nothing (one `failed_by` per hash and checker version on a row). The suspension, record.json defects and regression cases without a recorded outcome for the hash are separate fields (`suspended`, `defects`, `regression_unmeasured`) that never add to the count; `unresolved` still lists them, so designations and manifest flags disclose them. When records were measured on different cases, `rank_records` ranks first by `matched_failures` (failures on the cases measured for every record), then all distinct failures, then fewer unmeasured cases, then Q, and notes that a matched replay (`python -m fora.failures replay`, the coordinator's fallback ranking) is preferred. Pin qualification, the rollback recheck, the post-release check and `registry replay` now suspend or record WITH the exact failed cases (each `failed_by` carries `canonical`, `checker` and the captured `detail`); repair and comparison already passed them. `python -m fora.fallback backfill-failures [SLUG ...] --runs DIR [--dry-run]` (idempotent) fills `canonical`/`checker` on older entries and restores the failed cases that paired pins kept only in pin.json; `counts SLUG` is read-only. On a scratch copy of the 21 December registry the recorded blockers 3/4 (Cordeau), 1/5 (Hoffman) and 1/4 (Wang) become distinct failures 2/2, 3/3 and 2/2 |

## Deliberate deviations

1. **One track by default; two tracks on request.** Without `--tracks` each problem runs a single track:
   the "finalist" is the comparison's winner, compared directly with the incumbent, and `fora.toml [models]`
   lists one model order for every role, so author and reviewer share a model (`same_model: true` in every
   binding; not rejected outside a track). Issue 23: its releases are therefore NOT independently verified and are
   labelled so (`review_status` `same-family` or `unverified` in the approval binding, `state.json`, the registry
   record and every manifest; `[release] independent_review = "require"` holds them instead); production
   comparisons use `--paired`, which requires an approval by the other model family for every release. With `--tracks` the O/G pair runs as described in
   [Two-track mode](#two-track-mode-foratrackspy), with these differences from the design: the GPT model is
   not fixed once per comparison (A5 of `opus-author` may fall back from Astra to Sol, and `gpt-author`'s
   authors likewise; the bindings record which answered; a paired run, `--paired`, pins one GPT model with no
   fallback, see [Paired runs](#paired-runs-amendment-p14-forapairedpy)); the cross-track comparison does not include the
   previously released solver (`algorithms/<slug>/solve.py` of an earlier run) as an incumbent; research
   memory across problems is still written as events happen, not after both tracks close; and the two A5
   contexts do not cross-check each other's cases before search (deviation 4).
2. **A6, within limits.** A6 is a separate role, but: (a) A5 does not review A6's generator or families
   (each case's feasibility rests on its planted witness and the published checker; coverage and difficulty
   are measured, not reviewed); (b) since the amendment (P0·3) A6 makes training data only: the scored
   validation suites come from A5's two own generators (independent role, context, prompt and construction
   method); (c) the adversarial
   loop runs once per improve phase against the incumbent, not per candidate; (d) its feasibility defeats
   become blocking REGRESSION cases and trigger the failure-driven repair (`[data.adversary] block`); its
   quality-only defeats stay TRAIN and VALIDATION evidence; (e) C2 has no "weak tests -> A6" branch;
   (f) the generator role `generator` (contract 1) is kept only for compatibility.
3. **Training cases with the baseline, the adversarial loop after it.** With `[data] gate > 0` (default) A6's
   TRAIN and VALIDATION are built in baseline step 1, concurrently with A1 and A5, for A2's feasibility gate;
   the adversarial loop still runs at the start of the improve phase (it needs a verified incumbent). With
   `gate = 0` everything A6 does runs in the improve phase.
4. **Validation suite by the coordinator alone.** No cross-checking of validation cases by two A5 contexts.
5. **C3 for the proposed winner only.** A5 reviews the candidate the selection proposes (then the next
   eligible one if rejected), not every A3 child; "surprising results" are not detected separately. Rejected
   A3/A4 work is recorded. The failure-driven repair routes an A3 or A4 feasibility failure on a blocking
   case deterministically (revert to the baseline line, exclude the module) rather than by a new A3/A4
   search; the failing cases are A3/A4 training evidence for their next search.
6. **References** are the frozen baseline's objectives per case (never official references); a case the
   baseline did not solve has no reference, and a feasible result there scores 1.
7. **Progress over blocking at C0 and C1.** C0 still on REVISE after `formulation_revisions` revisions, and
   a C0 or C1 HOLD, proceed with the open points recorded; C2 and C5 are the gates that decide.
8. **Time accounting** (`coordinator.phase_clock`, `CLOCK_RULE`). A standalone run: only time spent inside a
   phase counts against `[budget] compute_minutes` (there is no longer a wait between passes: each problem's
   phases run back to back). A paired run's track: the problem's one declared budget is the limit, an absolute
   deadline (`[run] deadline_at` from `budget.json` `tracks_deadline`) in every phase and every resume; `[budget]
   compute_minutes` neither shortens nor extends it (it used to clip every paired track to 100 minutes, whatever the
   planner granted: Barnhart 144.4, Hoffman 154.6, Wang 150.6 minutes in a replay of the 200-minute default). A phase
   whose process died without closing its clock is counted up to its last recorded event when the next phase starts
   (state `clock.recovered`), and `fora.run --paired --run-id` resumes a run with its own `budget.json` and `pin.json`
   (`paired.resumed_budget`): the clock never restarts.
9. **Memory is written as events happen** (there is no "both tracks closed" moment in one track).
10. **Docker replay covers every public case, every required regression case and the whole fresh final
    suite** (`[run] docker_stress` and `docker_regressions`, default "all"; a number caps them, chosen by
    `docker_gate.pick`: cases that passed natively, most optional features first, then the fastest native runs). Each case keeps its time limit: on this Mac the amd64 image runs
    under emulation, so the replay judges correctness only, and a stress-case TIMEOUT under emulation is
    recorded but does not block (it does on a native amd64 host); a crash, memory kill, missing, invalid or
    infeasible answer blocks. The checker container has the same 4 GB cap and, under emulation, was killed
    (exit 137) on a 25,000-column hoffman1993 stress case whose solution the native checker accepted:
    `docker_gate.recheck` judges the image's solution with the published checker natively whenever the checker
    (not the solver) fails in its container. Cost: about (public + 2) x (limit + container start) per release, within
    `final_testing_minutes`. The other held-out cases run natively. When Docker or the images are missing, C5
    proceeds natively and records `docker: unavailable`; a replay that errors fails the gate.
11. **C uses A2's integration check** even though the module was searched on the baseline itself, so C and
    HC go through the same compatibility check; HC is skipped when A3 found nothing.
12. **Fast-agreement rule not implemented** (design section 8: ask A6 for contrasting cases when both
    tracks agree quickly), in either mode.
13. **The sealed C2 stress set joins the improve phase's head-to-head** as a feasibility gate (requirement 15:
    feasibility on sealed cases is a hard gate), beyond the design's "C2 only": its rows stay in
    `a5_private/`, blockers count them without names, and nothing about them reaches an author or memory.
14. **Screened-out candidates are not reviewed and not run in full.** The screen runs at reduced limits, so it
    can reject a candidate that would have caught up at the full limit; the 2% tolerance and the paired
    reference (the anchor at the same reduced limit) keep that rare, and the decision is recorded.
15. **Variability reruns are as-is today.** No generated solver takes a seed; reruns measure timing-driven
    variation only. A solver whose `solve()` declares `seed` gets a new seed per rerun.
16. **A release contest needs time inside the C5 reserve.** When the head-to-head against another run's
    published version does not fit, the new version is kept out and the published one stays.
17. **Restarts are for A3 only.** A4's search keeps its single run (its budget is small and its fitness
    already includes the validator).
18. **Post-release check without a previous version** (the first release) cannot roll back: the version
    stays published, the failure is recorded and treated as a failed C5 (A2 repairs in the baseline phase).
