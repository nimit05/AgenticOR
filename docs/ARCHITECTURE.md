# Architecture as built

This maps every section, checkpoint and table of the design
([FrontierOR-Agent-Architecture.md](FrontierOR-Agent-Architecture.md)) to the code that implements it, and
lists where this build deliberately differs. The module contracts are in [../CONTRACTS.md](../CONTRACTS.md).

The design describes **two parallel tracks** (O and G) with **six agents** each. This build runs **one
track with five agents**: A6's job is split between the coordinator's synthetic-instance generator and A5's
private stress generator, and cross-model review is a configuration choice (see deviations 1 and 2).

## Components

| Design component | Code |
|---|---|
| Coordinator (starts work, retries, budgets, freezes versions, compares, preserves the incumbent) | `fora/coordinator.py` (one process per problem and phase), `fora/run.py` (all problems, two passes, summary) |
| Evaluation engine (isolated runs, fixed checks, measurements; tests and scoring outside the search space) | `fora/engine.py` (`compose`, `evaluate`, `check`, `run_helper`), `fora/docker_gate.py` (official image replay) |
| Research memory | `fora/memory.py` (`state/memory/*.jsonl`, A5's `state/memory_private/`) |
| Static rules for generated code | `fora/safety.py` |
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
| A6 adversarial generator | not a separate agent: `fora/instances.py` (coordinator, role `generator`) and A5's private generator | TRAIN, VALIDATION and STRESS cases (deviation 2) |

Ownership rules: A5 never edits a solver (it returns `Review`s); only `_Run.promote` / `_Run._release` in
the coordinator change the incumbent or write `algorithms/<slug>/solve.py`; A2 is the only author of solver
code changes outside the searches; A4 owns its modules and their arguments.

## Section 2 · Workflow

| Design step (track flowchart, "inside each track") | Code |
|---|---|
| Freeze the problem, limits and incumbent | `build_context` (problem, settings, budget, deadline from `state.json` clock), `_Run` (state, kit, reviewed formulation) |
| A1 proposes a formulation; A5 records independent expectations (in parallel) | `_Run._baseline_body` step 1: `a1.formulate` (literature stage first, then the formulation) and `a5.prepare` in two threads; A5 sees only `Problem.spec_text()` |
| C0 · A5 accepts the formulation? Revise -> A1 | `_Run.c0` (bounded by `formulation_revisions`) |
| A2 builds a runnable solver | `_Run.build` -> `a2.build` for the rank-1 method (`a1.next_method`) |
| C1 · first run; model defect -> A1, code defect -> A2 | `_Run.develop`, stage C1: first public case + tiny + regression, `a5.review_first_run`, routing by owner |
| C2 · baseline passes reviewed tests? Repair -> A2 | `_Run.develop`, stage C2: public + tiny + regression + stress, `a5.review_baseline`, `a5.disclose` |
| Freeze the reviewed baseline | `_Run.freeze` (state `baseline` = `incumbent`), then an early C5 release |
| A6 builds training cases; A5 verifies them | `_Run.synthetic` -> `instances.make(role="generator")` for TRAIN and VALIDATION (witnesses checked by the published checker inside `fora.instances`) |
| A3 evolves the method; A4 explores mathematics when useful | `_Run.searches`: `a3.evolve` and `a4.research` in two threads from the same frozen baseline; A4 only if `a4.applicable`, else A3 gets A4's iterations and calls |
| C3 · A5 reviews proposed changes; A2 integrates; C4 | `_Run.admit` (certify, `a5.review_validity` per open family), `_Run.integrate` (`a2.integrate`), `_Run.choose` (`a5.review_candidate`, C3 or C4) |
| Compare B, H, C and HC | `_Run.compare`, `_Run.measure` -> `comparison.json` |
| Compare with the incumbent; C5; promote or keep | `_Run.choose`, `_Run.promote`, `_Run.release` / `_release`, `_Run.revert` |

Process model: `fora.run` starts `python -m fora.coordinator <slug> --phase baseline` for every problem
(`[run] concurrency` at once), then the improve phase for every problem. Inside a coordinator, parallel
steps are threads; A3 and A4 each start their own OpenEvolve process with its own folder, population,
seeds and checkpoints. Each problem has its own run folder.

## Section 3 · From literature to a baseline

| Design item | Code |
|---|---|
| Four questions per method; exact / relaxation / restriction; requirement ids | `Method` fields `applies`, `resources`, `reproducible`, `experiment`; `Formulation.model_kind`, `Requirement` |
| Method portfolio ranked so A2 gets a feasible solution early | `Formulation.methods` (rank 1 first); the coordinator tries them in rank order (`_Run.next_method`) |
| A2: requirement-to-code mapping, I/O outside the evolvable parts, time reserve, fallback | `Candidate.mapping`; generated-solver contract in CONTRACTS.md (EVOLVE-BLOCKs, deadline rule, never raises) |
| Tool table (HiGHS, CP-SAT, root separation, graph search) | A1/A2 prompts; `uses_mip` solvers export `export_model`/`to_variables` and call `separate()` at the root |
| A6 generation and difficulty | `fora/instances.py` (structure checked against the public instances, witnesses checked); A5's stress generator (deviation 2) |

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

## Section 4 · Independent checking

| Design item | Code |
|---|---|
| A5 starts from the problem only, before seeing A1's model or A2's code | `a5.prepare(problem, ctx)` runs in parallel with `a1.formulate`; the kit is frozen in `a5_private/coordinator-kit.json` |
| Independent objective and invariants; run the published checker too | A5's verifier (`a5.verify`); the engine always runs the published checker |
| Checks disagree: investigate before accepting; a wrong test is corrected against its requirement | The checker judges A5's enumerated tiny solutions with the verifier's recomputed `objective_value` (decisions, not brute-force arithmetic); a brute force whose objective still disagrees with checker and verifier gets one repair (`a5._fix_tiny`). Disagreements are audited at prepare time on those solutions, and again in any review whose evidence shows a verifier-vs-checker disagreement (`a5._resolve_disputes`, role `a5:audit`): each kind of disagreement (its form plus the invariant ids A5's verifier cites, `a5._dispute_kind`) is audited once per verifier version, at most 4 audits per run. A corrected verifier is adopted only if it agrees with the checker on the disputed solutions and on every enumerated tiny solution; the kit is updated (`I-AUDIT` invariant, notes) and the evidence reassessed. The verifier compares numbers with a 1e-6 relative tolerance and reads an omitted entry of an id-to-quantity map as zero unless the statement requires every entry. **Deviation:** the published checker defines feasibility for scoring in the Main track, so a solution it accepts, to which only A5's own checks object, blocks nothing and is routed to no author unless an audit of that kind found the checker lax (a stated requirement it does not test); otherwise the objection is recorded as an unconfirmed A5 hypothesis (`a5._settle_accepted`). A checker rejection still always blocks |
| Revise means a reproducible defect | A critique finding about the candidate that the run evidence does not show must carry a counterexample `instance`; `a5._reproduce` runs the candidate, the checker, A5's verifier and A5's enumeration on it. A reproduced failure confirms the finding and becomes a permanent `regression` case (`_Run.keep_witnesses`); an unreproduced one is recorded as a hypothesis (`untested`) and cannot make the decision REVISE |
| Cross-review of each deliverable | C0 `review_formulation` (A1), C1/C2 `review_first_run`/`review_baseline` (A2), C3 `review_candidate` (A3), C4 `review_validity` + `review_candidate` with a module (A4, A2+A4), C5 `review_release` |
| Bind each decision to part, version, hash, author, reviewer, tests | A5 writes the review record `reviews/C<k>-<n>.json` (next free number, held-out names aliased); `_Run.review` finds it and writes `reviews/C<k>-<n>.binding.json` (checkpoint, subject id, author, author and reviewer models, `same_model`, formulation version, phase, time) and a history entry; when A5 wrote no record (an error), the coordinator writes it |
| A changed artifact needs a new review | Every new candidate id (hash of solver + module) goes through C1/C2 or C3/C4 and C5 again |
| Reviewer unavailable: never mark an unchecked version verified | A review that fails twice becomes HOLD (never PASS); a budget-exhausted release review is HOLD |

Checkpoint table:

| Checkpoint | Trigger in code | What the coordinator does with the decision |
|---|---|---|
| C0 | after `formulate`, and after every A1 revision (also inside C1/C2 routing) | PASS: proceed. REVISE: `a1.revise`, re-review, at most `formulation_revisions` times, then proceed carrying the findings as open points. HOLD: proceed with the reviewed model, untested assumptions recorded in `state.formulation.untested` |
| C1 | first runnable candidate of a build or a rebuild | Report written to `a1/feedback-C1-<n>.json` and `a2/feedback-C1-<n>.json` even on PASS. PASS or HOLD: go to C2. REVISE: routing below |
| C2 | C1 passed, or a repair of a C2 failure | PASS: freeze, release. REVISE (or HOLD with an A1/A2 finding): routing below. HOLD without an owner: candidate held, next method. `evidence["disclosed"]` -> `a5.disclose` |
| C3 | the proposed winner of the comparison without an A4 module | PASS and gain > `threshold`: promote. Otherwise rejected (recorded), next eligible candidate |
| C4 | each A4 family left `open` by certification; a proposed winner with an A4 module | Family PASS -> `proved`; otherwise the module stays a hypothesis. Winner: as C3 |
| C5 | every release (the baseline early, then each promoted winner) | PASS + gate (public natively, Docker replay, dependencies): write the release. Otherwise: baseline -> back to A2; promoted winner -> revert to the last verified version |

C1/C2 routing (`_Run.develop`), from the owners of the review's confirmed findings (`_Run.owners`; not the
feedback keys, since A5 writes feedback for both A1 and A2 at every C1):

| Owners | Action |
|---|---|
| A1 only | `a1.revise` -> C0 on the corrected model -> `a2.build` afresh -> C1 |
| A2 (or A5/engine) only | `a2.repair` with A2's feedback and the report without undisclosed stress rows -> same checkpoint again |
| A1 and A2 | model first: `a1.revise` -> C0 -> `a2.repair` against the corrected model -> C1 |
| Same failure signature `same_failure_limit` times, or `repairs` repairs used | first time: back to the reviewed model (a fresh `a2.build`); second time: next method (`a1.next_method`); a frozen baseline whose release keeps failing stays the unreleased incumbent |

A failure signature is the status plus the message prefix (digits normalised) of every failed case, or the
confirmed findings when every case passed. A repair or build that returns nothing counts as a repeated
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
| Admission of a new family | `a4.certify` (refuted / certified / open on small cases: first public case + tiny), then `_Run.admit`: `a5.review_validity` for open families; `Strengthening.admitted()` requires every family certified or proved. Others are recorded in `state.hypotheses` and in memory as conjectures, and stay out of the solver |
| No useful relaxation: budget to A3 | `a4.applicable(baseline)` false -> A3 gets `research_iterations` and A4's unused calls (recorded) |

## Section 7 · Evaluation and selection

| Design item | Code |
|---|---|
| Four-way comparison on the same instances and limits from a clean state | `_Run.compare`: B (frozen baseline), I (the incumbent, if it is no longer the baseline), H (A3's best), C (`a2.integrate(baseline, module)`), HC (`a2.integrate(H, module)`), each on public + validation + tiny + regression with `engine.evaluate` (fresh temporary folders per run); skipped variants keep their reason |
| Correctness and reliability first | `_Run.measure` blockers: failed public case, failure on a known-feasible case (baseline-solved, regression, tiny expected feasible), missing output (crash, timeout, memory, no output, invalid JSON, too large), a strengthening that is not the admitted module |
| Fixed, direction-aware references; failures score zero | `references` = the frozen baseline's objectives on every case (`state.references`); `Report.quality` (official score, failures 0) |
| Rank: quality, then reliability, then time | `_Run.choose`: quality gain over the incumbent above `threshold`; within a `threshold` band: failures, timeouts, worst per-case regression, peak memory, time share |
| Verify the proposed replacement | A5 C3/C4 review, then C5 (`_Run.promote` -> `_Run.release`) |
| Only the coordinator writes `algorithms/<slug>/solve.py` | `_Run._release`, on PASS only, atomically; `release/release.json` records the source hash, review, gate, versions and reason |
| Data separation | see below |

Data separation as enforced by the coordinator:

| Data | Made by | Reaches |
|---|---|---|
| Public instances | portal | everyone, via the engine |
| Tiny cases | A5 | evaluations at C1, C2, references, comparison |
| TRAIN | `instances.make` in the coordinator's context | A3 and A4 (with references and known solutions for public + train only) |
| VALIDATION | `instances.make` in the coordinator's context | the reference run, the comparison and A5's C3/C4 evidence; never A3/A4 (`search_refs`, `known_visible` exclude them) |
| STRESS | A5's private generator | C2 and C5 runs and A5's reviews only; `_Run.visible` strips them from every report given to A2; stress results never enter memory or prompts (findings naming them go to A5's private memory) |
| REGRESSION | `a5.disclose` of failed stress cases | everyone; part of C1, C2, the comparison and C5 |

## Section 8 · Feedback, memory, stopping

| Design item | Code |
|---|---|
| First-run report to A1 and A2 even on PASS | `_Run.route_feedback` |
| Finding-owner table | C1/C2 routing above (A1, A2, both); A3/A4 rejections are recorded with the reason (`comparison.json`, memory `experiments`) |
| Minimum review record | `reviews/C<k>-<n>.json` (A5's Review: findings with observation, hypothesis, witness, owner, severity, retest; evidence) + `C<k>-<n>.binding.json` |
| Memory: literature, algorithms, mathematics, failures, experiments | A1's literature stage writes literature (one record per dossier), A1 mathematics; the coordinator writes `experiments` (baseline freeze, every promotion, rejection, release and revert with its reason), `failures` (confirmed findings with a witness), `mathematics` (admitted families; excluded ones flagged as conjectures) |
| One budget per problem; reserve for validation, stress and Docker replay | `Budget(calls, deadline)`; `state.clock` spans both phases; development stops `final_testing_minutes` before the deadline (`_Run.dev_deadline`); the search window also leaves room for the four-way comparison and the decisions (`_Run.searches`); `_Run.need` checks the time before each evaluation stage |
| Redirect A4's allocation when it cannot help | `a4.applicable` false -> A3 |
| Repeated failure | `same_failure_limit` -> back to the reviewed model -> next method; incumbent preserved |
| Plateau | A3/A4 `patience` (early stop inside the searches) |
| Deadline | `BudgetExceeded` in any stage stops generation; the incumbent is verified and released if it has not been; a problem without a verified baseline is `unresolved`. Model calls end at the budget deadline (`llm.chat(deadline=)`: no attempt starts after it, each request times out at it), and `fora.run` kills a coordinator still running `compute_minutes` (unspent) + `final_testing_minutes` + 15 min after its start, with every process below it and the Docker containers working on its run folder (`docker_gate.cleanup`); the kill is recorded in `state.json` |

## Section 9 · Main Track boundary

| Rule | Code |
|---|---|
| Algorithms produced by the workflow | solver text only from model replies; `engine.compose` concatenates fixed hooks and loader |
| Sandbox: no network, 2 vCPU, 4 GB, per-instance limit | `engine.run_case` (thread caps, memory rlimit and peak measurement, kill at the limit), `docker_gate.replay` at C5 |
| A public failure zeroes the problem | C5 gate: every public case natively and in Docker must pass before a release |
| Stage 2 checkers private | A5's independent verifier and tests stay in the loop even with a published checker |

## Section 10 · Pilots

Not code: run `python -m fora.run barnhart2000 hoffman1993` and read `comparison.json`, `reviews/` and the
summary.

## Deliberate deviations

1. **One track, not two.** No O/G pair of tracks and no paired finalist comparison across tracks. Each
   problem runs a single track; the "finalist" is the comparison's winner, compared directly with the
   incumbent. Cross-model review is configured, not enforced: `fora.toml [models]` lists one model order
   for every role, so author and reviewer share a model unless `a5` is changed; each review record carries
   `same_model` so this stays visible. A review by the authoring model is not rejected.
2. **No separate A6.** Training and validation cases come from `fora.instances` in the coordinator's
   context (role `generator`); held-out stress cases from A5's private generator. There is no adversarial
   loop that searches for instances defeating the current baseline, and C2 has no "weak tests -> A6" branch.
   Fresh stress cases replace disclosed ones (`a5.disclose`).
3. **Training cases after the baseline.** TRAIN and VALIDATION are generated at the start of the improve
   phase, not concurrently with the baseline; C2 relies on public, tiny, regression and stress cases.
4. **Validation suite by the coordinator alone.** No cross-checking of validation cases by two A5 contexts.
5. **C3 for the proposed winner only.** A5 reviews the candidate the selection proposes (then the next
   eligible one if rejected), not every A3 child; "surprising results" are not detected separately. Rejected
   A3/A4 work is recorded, but there is no automatic A3/A4 repair loop on A5's feedback.
6. **References** are the frozen baseline's objectives per case (never official references); a case the
   baseline did not solve has no reference, and a feasible result there scores 1.
7. **Progress over blocking at C0 and C1.** C0 still on REVISE after `formulation_revisions` revisions, and
   a C0 or C1 HOLD, proceed with the open points recorded; C2 and C5 are the gates that decide.
8. **Time accounting.** Only time spent inside a phase counts against `compute_minutes`, so the wait
   between the two passes of `fora.run` does not eat a problem's improvement time.
9. **Memory is written as events happen** (there is no "both tracks closed" moment in one track).
10. **Docker replay covers the public cases** (held-out cases run natively). When Docker or the images are
    missing, C5 proceeds natively and records `docker: unavailable`; a replay that errors fails the gate.
11. **C uses A2's integration check** even though the module was searched on the baseline itself, so C and
    HC go through the same compatibility check; HC is skipped when A3 found nothing.
12. **Fast-agreement rule not implemented** (design section 8: ask A6 for contrasting cases when both
    tracks agree quickly); with one track there is nothing to agree.
