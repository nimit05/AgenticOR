# FrontierOR five-agent workflow

LLM agents design Python solvers for the [FrontierOR Challenge](https://frontieror-challenge.com) Main Track
problems: each solver runs alone with 2 vCPU, 4 GB, no network and a 10, 60 or 300 second limit per instance,
and a published checker verifies its solutions. This repository is the development workflow, not a solver:
every solver line comes from a recorded model reply.

The design is [docs/FrontierOR-Agent-Architecture.md](docs/FrontierOR-Agent-Architecture.md). How each part of
it maps to code, and where this build deliberately differs, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
The build contracts between modules are in [CONTRACTS.md](CONTRACTS.md). The opt-in mode in which both models build one
solver portfolio together (`fora.run --combined`) is in [docs/COMBINED.md](docs/COMBINED.md).

| Agent | Module | Delivers |
|---|---|---|
| A1 literature and formulation | `fora/agents/a1_literature.py`, `fora/agents/a1_formulation.py` | Literature dossier, ranked methods citing it, requirements R1.., the mathematical model |
| A2 systems programmer | `fora/agents/a2_programmer.py` | Runnable solver, repairs, integration of A4 modules |
| A3 algorithm evolution | `fora/agents/a3_evolution.py` + `fora/evolve_*.py` | OpenEvolve search over the solver's EVOLVE-BLOCKs |
| A4 OR researcher | `fora/agents/a4_research.py` + `fora/agents/cut_validator.py` + `fora/relaxation.py` | OpenEvolve search over cut separation, with a fixed validator; reviewed decomposition proposals (Lagrangian relaxation and recovery) checked exactly on tiny cases |
| A5 independent checker | `fora/agents/a5_checker.py` | Its own verifier, tiny cases, sealed C2 stress and a fresh C5 stress set per release, reviews C0-C5 |
| A6 adversarial generator | `fora/agents/a6_adversary.py` + `fora/instances.py`, `fora/coverage.py` | Feature list from the statement and schema, a knob-based generator (size, density, tightness, hardness), TRAIN with planted witnesses, cases that defeat the incumbent and their twins (all training data, 0% of the promotion score), `coverage.json`; the scored validation suites are A5's (`a5_checker.draw_suite`, `fora/suites.py`) |
| Coordinator | `fora/coordinator.py`, `fora/run.py` | Checkpoints, routing, budgets, incumbent, selection, release |

## Setup

```sh
./setup.sh
```

`setup.sh` clones the official starter toolkit (pinned revision) into `starter/`, builds its Python 3.14
environment (`starter/.venv`, used for the framework, the coordinator and the Docker gate) and a Python 3.12
environment with OpenEvolve (`.venv-evolve`, used by the A3 and A4 searches). It needs `git` and
[`uv`](https://docs.astral.sh/uv/). Setup also initializes the [protected registry](docs/PROTECTION.md)
once. Existing installations can use `starter/.venv/bin/python -m fora.champions --init-default` to
install the eight protected incumbents without launching a workflow.

**Problem data.** The workflow reads `data/problems/<slug>/` (problem.json, instances/, checker/) and
`data/image/` (the official image's metadata and requirements lock). Download them with the starter (it
signs in through the browser and needs a team account), then copy them here:

```sh
(cd starter && uv run frontieror init)
cp -R starter/data data
```

or copy an existing `data/` folder. `--data DIR` points a run at another folder with the same layout.

**Algorithm environment.** The candidate solvers, the published checkers and A5's helper scripts run in
`.envs/python-3.14-*/venv`, built from the image's lock by the starter toolkit. `python -m fora.run` builds
it on its first run (needs `uv`), and reuses it afterwards.

**Docker (optional).** The release check (C5) replays the exact package in the official image when Docker
answers and the solver and checker images are present (`docker pull` the `pull` and `checker_pull` images
named in `data/image/image.json`). Without Docker the release is checked natively and `docker.json` says
`unavailable`. Pass `--no-docker` to skip it on purpose. On Apple Silicon the amd64 image runs under
emulation: it checks imports, crashes, feasibility and output format, not speed.

## Model access

Every model call goes through an OpenAI-compatible endpoint (for example a local proxy):

| Variable | Meaning | Default |
|---|---|---|
| `FORA_LLM_BASE` | Base URL of the chat-completions API | `http://127.0.0.1:8317/v1` |
| `FORA_LLM_KEY` | API key, sent as a bearer token | none |
| `FORA_STATE_DIR` | Where the shared token ledger `usage.jsonl` is written | `state/` |

The key is read from the environment only. It is never printed, logged or written to a file. Models per
role (`a1`..`a6`, `generator`), the reasoning effort, budgets and data settings are in `fora.toml` (the
datasets' difficulty knobs in `[data]`, the adversarial loop's bounds in `[data.adversary]`). To have
A5 review with a different model than the authors (the design's cross-review), give `a5` a different first
model from `a1`..`a4`; every review record notes whether author and reviewer used the same model.

**Independent review (issue 23).** Production comparisons use `--paired`: there every release needs an approval
by the other model family. The default single-track mode keeps one model order for every role, so its releases are
NOT independently verified: every release approval carries `review_status` (`independent`, `same-family` or
`unverified`: no answered reviewer model, no recorded author models, not bound to the full SHA-256 and the parent,
and since plan task 8 a silent provider fallback answering the approval call, a parent other than the expected one or
explicit root, or no authenticated protocol) in its review binding, the C5 record in `state.json`, the registry
record's provenance and every manifest (flagged "NOT independently verified"). `[release] independent_review =
"label"` (default) publishes such a release labelled, never over an independently verified incumbent nor as a weaker
reapproval of the same bytes; `"require"` holds it (the guaranteed chain still designates a flagged fallback).

**Promotion score (amendment section 4, plan task 8).** Only A5's ordinary and adversarial validation suites carry
quality weight: Q = 0.70 V + 0.30 A, repeats averaged within cases, then cases within groups; public, tiny, TRAIN,
regression, probe, stress and C5 cases are hard gates with zero weight. A challenger replaces an eligible incumbent
only when the ordinary gain and the combined gain both exceed max(0.0002, noise), no scored case drops more than 0.05
and every timed run keeps 5% of its limit; noise is half the largest within-case repeat range of either solver per
group, and a group without a repeated case holds the decision (insufficient evidence, never zero noise). Every report
derives its acceptance from that decision and shows results by scale and construction family.

**Feasibility first, a time budget from process start, and failure-driven repair** (CONTRACTS.md,
docs/ARCHITECTURE.md): generated solvers must reach a feasible solution that honours every hard constraint family
before improving, never answer with empty decisions on a feasible instance, and stop by
`max(0.5 x limit, 0.9 x limit - 1 s)` measured from process start (8 s of 10, 53 s of 60, 269 s of 300), anytime at
any instance size: the sandbox scores 0 a run still going at its limit, and generated cases have no size cap. `[data] gate` (default 2) builds A6's datasets in the baseline phase and
makes every A2 build answer that many feature-rich witnessed TRAIN cases feasibly before C1.
`[data.adversary] block` (default `"feasibility"`, or `"all"`, `"none"`) decides which A6 defeats become
blocking regression cases; an incumbent that fails one is sent back to its author in the improve phase
(`[budget] repair_switches` other methods at most) and is replaced only by a repair that passes C2 and C5.

## Literature

A1's literature stage needs no key: it uses Crossref, arXiv and OpenCitations with a generic
User-Agent (no e-mail). Set `OPENALEX_API_KEY` and/or `S2_API_KEY` (free keys) to add OpenAlex and Semantic
Scholar, which rate-limit anonymous requests. Settings are in `fora.toml [literature]`; answers are cached
under `state/literature/`. Build the dossiers alone (no solvers run, two model calls per problem):

```sh
starter/.venv/bin/python -m fora.agents.a1_literature                    # every problem in data/problems
starter/.venv/bin/python -m fora.agents.a1_literature hoffman1993 --force  # rebuild one (ignore the reuse cache)
```

## Commands

Run everything (each problem as one pipeline, its baseline phase then its improve phase, `--concurrency`
problems at once; a slow or failed problem never delays another):

```sh
export FORA_LLM_KEY=...                        # in your shell, never in a file in the repository
starter/.venv/bin/python -m fora.run           # all problems in data/problems
starter/.venv/bin/python -m fora.run barnhart2000 hoffman1993 --concurrency 2
starter/.venv/bin/python -m fora.run --phase baseline          # the baseline phase only
starter/.venv/bin/python -m fora.run --phase improve           # the improve phase on each problem's latest run
starter/.venv/bin/python -m fora.run --no-docker --set budget.compute_minutes=60 --set budget.calls.a3=60
```

One problem, one phase (what `fora.run` starts for each problem):

```sh
starter/.venv/bin/python -m fora.coordinator barnhart2000 --phase baseline --run-id 20261219-120000
starter/.venv/bin/python -m fora.coordinator barnhart2000 --phase improve      # latest run of the problem
```

Options shared by both: `--data DIR`, `--python ALGO_PY` (the algorithm environment's interpreter),
`--set section.key=value` (any `fora.toml` value; the value is parsed as TOML, nested keys such as
`budget.calls.a3=50` keep the rest of the table). `fora.run` also takes `--concurrency N` (problems at
once, default `[run] concurrency`; with `--tracks` or `--paired` it counts (problem, track) jobs, and a problem
starts only when all its tracks can start together), `--run-id ID` and `--no-docker`.

`fora.run` prints a summary table and saves `runs/summary-<time>.json` (`-2`, `-3`, ... when another
invocation started in the same second; run folders are reserved the same way): per problem the released
candidate (id, origin, method), the published release (ledger version, run), its public objectives, held-out results (stress, regression, validation), the Docker
verdict, model calls and tokens per role (from the run's `calls*.jsonl`), minutes used, the selection
decision and any unresolved reasons.

Releases (`fora/release.py`; the ledger of every verified version per problem, `algorithms/<slug>/solve.py`
is a byte-identical copy of the current one):

```sh
starter/.venv/bin/python -m fora.release list                      # every problem: versions, status, current (*)
starter/.venv/bin/python -m fora.release show hoffman1993 v2       # one version: scores, head-to-head, reviews
starter/.venv/bin/python -m fora.release rollback hoffman1993      # back to the previous verified version
starter/.venv/bin/python -m fora.release rollback hoffman1993 --to v1 --why "regression seen in testing"
starter/.venv/bin/python -m fora.release verify hoffman1993 --repair --run   # pointer bytes; replay public cases
starter/.venv/bin/python -m fora.release adopt hoffman1993 runs/hoffman1993/<id>/release/solve.py --run-dir runs/hoffman1993/<id>
```

The shared registry (`fora/registry.py`) decides submission eligibility across worktrees. The default
`../registry-protected` sits beside the worktree. The `FORA_REGISTRY` environment variable takes
precedence over `[registry] path`, which overrides the default. Only a confirmed public failure
suspends a protected champion. The following commands inspect or build local packages.

```sh
starter/.venv/bin/python -m fora.registry import-ledger state/releases --runs runs   # migrate a worktree's ledger (restores
                                                                                     # its failures as regression cases)
starter/.venv/bin/python -m fora.registry list                                       # incumbents, eligible, suspended, awaiting
starter/.venv/bin/python -m fora.registry regressions cordeau2006                    # restored cases, checker verdicts, failed_by
starter/.venv/bin/python -m fora.registry seal-regressions --dry-run                 # issue 07: seal indexes written before the
                                                                                     # seal (rerun without --dry-run; idempotent)
starter/.venv/bin/python -m fora.registry replay cordeau2006 c82b73ba455c --suspend  # replay recorded bytes on the regression suite
starter/.venv/bin/python -m fora.registry import-package <archive> --label "submission 2"  # archived solvers: awaiting qualification
starter/.venv/bin/python -m fora.registry import-ledger ../AgenticOR-five-x/state/releases --runs ../AgenticOR-five-x/runs --awaiting
starter/.venv/bin/python -m fora.registry inventory                                  # every archived hash and its disposition
starter/.venv/bin/python -m fora.registry requalify-loader --dry-run                # reviewer P0: solvers whose answer was over
                                                                                     # 16 MiB under the spaced loader, recomposed
                                                                                     # compactly as NEW candidates awaiting
                                                                                     # qualification (paired runs do it at the pin)
starter/.venv/bin/python -m fora.failures replay cordeau2006 --out /tmp/diag          # replay suspended bytes natively: failure
                                                                                     # details under --out only (read-only)
starter/.venv/bin/python -m fora.fallback counts cordeau2006                         # distinct confirmed failures per record
starter/.venv/bin/python -m fora.lineage backfill hoffman1993 stocksim2026          # plan task 2: who made each designated
                                                                                     # record (run, track, phase, authors, bound
                                                                                     # reviews); a DRY RUN unless --apply, which
                                                                                     # only adds attachments (idempotent)
starter/.venv/bin/python -m fora.fallback backfill-failures --runs runs --dry-run    # issue 21 migration (idempotent)
starter/.venv/bin/python -m fora.registry dispositions --evidence ../AgenticOR-five* --record --dry-run  # one disposition per archived hash (issue 03)
                                                                                     # and its route (plan task 9): awaiting, qualified,
                                                                                     # suspended, diagnostic-only or ineligible
starter/.venv/bin/python -m fora.suites share state/suites --worktree NAME --runs runs   # share a store's exposure history
starter/.venv/bin/python -m fora.suites reset-exposure SLUG --why TEXT       # UNKNOWN exposure records (corrupt, lost, rolled back)
starter/.venv/bin/python -m fora.suites import-history ROOT... --rebuild TEXT  # reset them and rebuild from run artefacts
starter/.venv/bin/python -m fora.suites import-history ../AgenticOR-five* --dry-run --report history.json  # archived training rows (issue 09)
starter/.venv/bin/python -m fora.submission snapshot hoffman1993 wang2019_lmts --out snap.json
starter/.venv/bin/python -m fora.submission build hoffman1993 wang2019_lmts --snapshot snap.json --out submissions/<name>
starter/.venv/bin/python -m fora.submission verify submissions/<name>            # recheck before you upload yourself
                                                                                 # (coverage, freshness; issues 22, 24)
```

Every requested problem gets an entry: the eligible incumbent, else the registry's fallback designation, else the
best recorded solver by the fallback criteria; every non-incumbent entry is flagged (`!!!` on the console;
`status`, `flags`, `unresolved` and `fallback_entries` in the manifest). A designation compares its whole pool on
matched evidence: a solver missing a measurement never wins by averaging fewer cases, and the designation keeps its
per-case evidence (missing cases, distinct blockers, Docker status, the pool's accounting), which the manifest's
`fallback.rank` and `unresolved` carry. The builder refuses only changed, stale or
tampered bytes (and a problem that never produced code). `verify` fails a package whose manifest misses, repeats or
adds a problem, or whose registry state moved since its snapshot (a new regression case, a publication, a changed
designation), even with unchanged solver files: rebuild it from a fresh snapshot. Each row names the publication
that authorized its bytes beside their original generation (issue 17). The release contest and a paired run's common comparison
also bring every eligible historical version of the registry (and every qualified archived candidate,
`registry.contenders`) into the same comparison; one that wins goes through C5 on its exact bytes (natively and in
Docker) and is re-published. Archived solvers (earlier submissions, other worktrees' ledgers) are imported as
candidates awaiting qualification: never eligible or incumbent through import. Test exposure (which inputs served as
training, regression or validation, and which generators made training data) is shared by every worktree beside the
registry, so an imported solver's training cases never become another worktree's scored validation.

Two cross-model tracks per problem (design section 2; off by default). `opus-author`: Opus 5.5 writes the
literature review, formulation, solver, searches and A6's cases while Astra (then Sol) is A5; `gpt-author`:
the reverse. Both run the whole pipeline in parallel in `runs/<slug>/<run id>/<track>/`; then each finalist is
re-checked by the other track's A5 on fresh sealed cases neither track saw, the finalists run head-to-head,
and one is released to `algorithms/<slug>/solve.py` (record: `runs/<slug>/<run id>/cross/cross.json`; details
in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#two-track-mode-foratrackspy)):

```sh
starter/.venv/bin/python -m fora.run --tracks hoffman1993              # both tracks, both phases, cross step
starter/.venv/bin/python -m fora.tracks cross hoffman1993 --run-id ID   # the cross step again
starter/.venv/bin/python -m fora.tracks summary hoffman1993 --run-id ID # the tracks summary
```

Track definitions, the cross reviewer (`other-track` or `opposite`) and the cross step's limits are in
`fora.toml [tracks]`. Each track spends the whole `[budget]`, so a two-track run costs about twice a single
one in calls and tokens, half of them on Claude.

Paired runs (amendment section 2, rollout P1·4; `fora.toml [paired]`): the same two tracks, each improving TWO
starting solvers, a copy of the registry's eligible incumbent (bytes and SHA-256 pinned at run start) and a fresh
solver built without seeing it. One GPT model is pinned for the pair (Astra 6.3; no fallback list); every review must
be by the other model family; a defect the opposite-model audit confirms in A5's tests holds that track's nominees
until A5's tests are corrected (`[paired] audit = "hold"`, the default). Both tracks close before one common comparison (fora.selection) on the suites their A5
froze before search; C5 runs on the one winner; the registry publishes it (record:
`runs/<slug>/<run id>/final/paired.json`; details in
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#paired-runs-amendment-p14-forapairedpy)). The evaluation protocol is
frozen at launch (`protocol.json`, binding the specification, checker and environment, the model pair, the code and,
since plan task 8, the whole effective configuration with its budgets and any strategy switches, the seeds and the
reference rule, under one canonical digest; `launch.json`, `pin.json` and `budget.json` name that digest). Every step
authenticates it before use: a queued problem's budget declaration, a resume, each track's phase (which runs under the
frozen configuration, never `fora.toml` as edited since), the budget-hold rescue and finalize. Finalize uses it even
when `fora.toml` or `--set` changed since (the differences are reported); every step holds before anything opens when
the code, the checker or the environment changed, or when the protocol the launch recorded is missing, malformed,
rewritten or its digests stripped (issue 14); only a run demonstrably older than protocol freezing is finalized as
legacy. The budget is planned before dispatch
(issue 13): it counts each track's real starting points and an eligible control only, keeps the tracks' planned work
(`[paired] plan_work`: the shared preparation and the fresh build as the problem's recent runs observed them, else
`prepare_minutes` and `build_minutes`, the audit, A6's loop, and every reserved line's references, checks, protected
search window and nomination; `budget.json` `work`) and at least `[paired] dev_min_minutes` (default 60) for the tracks
and the `[fallback]` reserve when nothing is eligible, and admits historical versions by a deterministic rotation (the
rest deferred in the registry's `deferred.json`, taken first next run). When the work does not fit, the optional history
and nominee slots go first, then the nomination variants beyond B and one finalist, then the secondary fresh line's
reservation (each listed with its reason), then the development minimum alone ("short"); when even that cannot fit, the
budget holds and no track starts (the guaranteed chain keeps a solver). A final step short
of time drops contenders by the rule declared in `budget.json`, or holds:

```sh
starter/.venv/bin/python -m fora.run --paired hoffman1993                 # pin, budget, both tracks, finalize
starter/.venv/bin/python -m fora.run --paired hoffman1993 --run-id ID     # resume: the declared deadline stands; a
                                                                          # track that closed is not launched again
starter/.venv/bin/python -m fora.paired finalize hoffman1993 --run-id ID  # the common comparison again
starter/.venv/bin/python -m fora.paired show hoffman1993 --run-id ID      # the paired record
starter/.venv/bin/python -m fora.run --combined hoffman1993               # one team of both models instead of two tracks
starter/.venv/bin/python -m fora.preflight --combined                     # its offline rehearsal
```

A plain `--combined` leaves the advanced strategies off. Switch them on explicitly with `--set strategy.alns=true --set
strategy.relaxation=true --set strategy.hybrid=true`; the rehearsal prints the full command
([docs/COMBINED.md](docs/COMBINED.md), "Launch, final step and round scheduling").

A6's datasets for one problem on their own (analysis, generator, TRAIN, coverage report; with
`--incumbent`, the adversarial loop against that solver, which is run but never shown to A6):

```sh
starter/.venv/bin/python -m fora.agents.a6_adversary hoffman1993 --incumbent algorithms/hoffman1993/solve.py
```

Tests (offline: a fake model, mocked agents where needed, no Docker):

```sh
starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_*.py' -v
starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_coord*.py' -v    # coordinator only
```

## Budgets and stopping

Per problem (`fora.toml [budget]`): model calls per role, `compute_minutes` of wall clock for both phases
together (only time spent inside a phase counts, so a problem waiting for the other problems' baseline pass
keeps its improvement time; a paired run's tracks end instead by the problem's one declared budget, an absolute
deadline in every phase and on resume, which `[budget] compute_minutes` never clips), `final_testing_minutes` reserved for the release check, `repairs` per build,
`formulation_revisions` per C0 loop, `same_failure_limit`, search iterations, `patience` and the smallest
quality gain that counts (`threshold`). When the deadline nears, the coordinator stops generating and
verifies and releases the incumbent. No problem ever ends unresolved (`[fallback]`, docs/ARCHITECTURE.md "Always a
solver"): with nothing eligible, the coordinator rolls back to an earlier eligible release, else designates the best
available solver in the registry (`fallback`: it passes every public case; ranked by public cases, then blocking
feasibility failures, then validation score), keeps working until its deadline on A2's simple feasible construction
while none passes the public cases, and as a last resort designates the best candidate anyway (`last-resort`). Both
are flagged loudly in every package.
Solver strategies (`[strategy]`, implementation plan task 10, all off by default so the current behaviour is the
control): `plan = true` asks A1 for a strategy plan on the rank-1 method (constructive, exact or local-search), `alns`,
`relaxation` and `hybrid` add the experimental families (hybrid needs both). The plan of the method in use reaches A2,
A3 (its component and strategy levels, with the variant, parent and seed recorded in the job and every evolved
candidate), A4 (as guidance) and A5; it uses the existing roles and call limits, is fixed in state.json `strategy` at
the run's first enabled use, and is bound by the paired protocol. A parent without safe edit boundaries stays a control.
With `alns = true` a method whose plan selects alns is built and evolved as a feasibility-first adaptive large
neighbourhood search (plan task 11, `fora/alns.py`): A2 gets the ALNS contract and must lay the solver out with an
evolvable `ALNS_CONFIG` and fixed `ALNS_STATS` (layout gaps go back to A2), A3 gets the reward rules in every level, and
only development evaluations (the A3 evaluator, `fora.ablation`) read `ALNS_STATS` after the answer is written, so the
released program never carries diagnostics. `fora.ablation.adaptive_vs_fixed` compares adaptive operator selection
with the same operators at fixed weights under equal time, inputs, seeds and caps, with the time to the first
feasible answer apart from the improvement after it.

With `relaxation` on, a parent whose plan selects `decomposition` reaches A4's second path (plan task 12; no MIP export
needed): A4 proposes a Lagrangian decomposition (`fora/relaxation.py`: the coupling constraints by requirement id, the
sign conventions, the retained set, the multipliers, the subproblems and their accuracy, the recovery, the steps, the
stop conditions and the status of any bound claim), A5 reviews its mathematics at C4, any bound claim must pass the
exact tiny-case checks (`fora.relaxation.check`: dual bound <= optimum <= feasible cost) and a sound review or it is
removed, and A2 integrates the approved version into the solver body (variant `R`, reviewed at C3 like any change).
With `hybrid` on as well, a plan that selects `hybrid` (plan task 13, `fora/hybrid.py`) is built as the unpriced ALNS
first and priced by the same reviewed proposal; A2 then combines the tested ALNS body with the approved prices (priced
removal operators mixed with unpriced ones, prices refreshed only with time left, the unpriced search kept as the
fallback). Each strategy line of a paired run then ends its development comparison with `fora.ablation.five`: the
unchanged parent, fixed weights, ALNS, relaxation and the hybrid on development cases with the `[strategy]` seed
schedule, each method's contribution reported apart (`development/<line>/ablation.json`). The hybrid is nominated only
when the matched measurements are complete, pricing was used and it beats both the stronger individual method
and the same solver with pricing disabled. The planner reserves up to six variants for that control. The coordinator
freezes the nominee with the study digest before validation and checks the evidence again at finalization.
When A3 stops early with time and calls left (`fora/plateau.py`, `[plateau]`), the coordinator restarts it
from the best program with a new seed at the level it has not tried, or, when every program tied the seed
(the training cases do not discriminate), on harder TRAIN cases from A6's generator; otherwise it stops and
gives the spare time to selection (one more rerun per contender). Each decision and its reason is in
`state.json` `search_decisions` and the history. Runs during which the host slept (lid closed: wall clock
ahead of the monotonic clock by more than 2 s) are repeated, at most twice, and never count as timeouts.
Model calls stop at the deadline too. As a last resort `fora.run` kills a coordinator phase that is still
running 15 minutes after its unspent budget plus the release reserve (with every process it started and the
Docker containers working on its run folder) and records the kill in its `state.json`; the other problems go on.
Ctrl+C (SIGINT, or SIGTERM) stops the whole `fora.run`: every running coordinator is killed the same way, nothing
further is launched (no next phase, rescue phase, cross step or paired finalize), each stopped run is marked
`interrupted` in its `state.json`, and `fora.run` exits with code 130. An interrupted problem gets no automatic
rescue (the user stopped it); `python -m fora.coordinator SLUG --phase rescue --run-id ID` runs the guaranteed chain
on a single-track run. A paired run's single budget starts when that problem's tracks start, not at launch, so
problems waiting for a slot keep their whole window.

## Rollout

### Rehearse the eight-problem run

Run these commands from the checkout that will perform the experiment. The plain preflight is offline. The second
command also inspects the installed Docker images and reads the proxy's model list. Neither command starts a paid
job or uploads a package. Set `FORA_LLM_KEY` in your shell if the proxy requires authentication.

```sh
starter/.venv/bin/python -B -m fora.preflight
starter/.venv/bin/python -B -m fora.preflight --docker --models
```

Preflight copies the registry to a temporary directory, redirects package paths, upgrades verified v1 regression
seals and recovers historical authorship there. It checks all 16 worker configurations, both reviewer directions,
each designated repair parent, full budget reservations and a dry package build and verification. The temporary
package uses the current registry choices. This rehearsal skips solver qualification, model generation and scoring.
A model list confirms route names only. The live workers verify which model actually answered.

The full profile in [preflight.py](fora/preflight.py) leaves development defaults unchanged. It enables ALNS,
Lagrangian relaxation and the hybrid, allows two attempts to revise missing training shapes and reserves 30 minutes
for fallback when needed. It considers up to eight candidates per source. It uses the case limits for planning,
so the estimate is independent of previous runs stored in sibling checkouts. The default is 540 minutes per
problem shared by both directions. Four coordinator slots permit two problems at a time, or about 36 hours for
four full waves before setup, rechecks and shutdown. Use `--minutes N` to rehearse another budget. A reduced plan
fails preflight. Real timing or a failed incumbent qualification may change the live plan.

**For a future authorized run**, the successful preflight prints three commands. The first upgrades regression
seals in the selected registry, committing the current time limits and expectations. The second attaches recovered
authorship, without changing eligibility. The third starts a fresh paid paired run. Check the first two commands'
reports for refusals or missing authors before starting the third. Keep the checkout fixed throughout the run.
Use its original run ID and settings for an interrupted run. The worker checks the pin and budget against
`dispatch.json`. Never reuse an old run ID for a new experiment.

Inspect `runs/summary-*-paired.json` and each `final/paired.json`. Check the final release decision, C5 and C5A,
actual search calls, missing scale tiers in track state, and unresolved fallback cases. A missing high-route
case remains a coverage gap. Before submission, take a new snapshot and build a clean package from all eight
problems. Use the commands below for a disposable rehearsal. The contest upload is a separate action.

### Regression tests

Run from the worktree root with `FORA_REGISTRY` unset. Tests use temporary registries and fake model replies.
The Docker smoke test runs a toy fixture when the installed images and daemon are available.

```sh
starter/.venv/bin/python -B -m unittest discover -s tests -t . -p 'test_*.py' -v
.venv-evolve/bin/python -B -c 'from fora import types, engine, llm, safety, evolve_worker, wrappers, lineage, strategy'
```

A wall-clock test (such as `test_search_a3`'s hard timeout) can fail on a loaded machine: rerun it alone before
treating it as a failure.

**Dry paired pilot** (`tests/test_dry_pilot.py`, a few seconds): one `fora.run --paired` launch of three toy problems,
both author directions, fake models, a fake clock and a scratch registry. It covers an eligible incumbent with an
archived entrant, a pin suspended at its qualification and a run without a parent. It also covers an interrupt
resumed 40 minutes later under the declared deadline, a checker error and a missing row retried as unknown, a silent
provider fallback that holds the release, and a stale package. It checks that both tracks close before the common
comparison opens and that the held release stays held in every report.

```sh
starter/.venv/bin/python -B -m unittest tests.test_dry_pilot -v
```

**Regression counts at launch** (plan task 14): `python -m fora.registry counts [SLUG ...] [--json]` prints, read-only,
each problem key's required regression cases, its restored cases and the other additions; every paired run records its
problem's counts in `budget.json` `"regressions"`. `tests/test_regression_counts.py` recomputes them on a disposable copy
of the registry (repointed first, as below) and compares them with the plan's; `docs/evaluation-matrix.md` holds the
plan's per-problem experiment matrix for pilot review (production code stays generic).

**Dry build** on a disposable copy of the registry. `tests/test_dry_build.py` runs it, plus one tampered copy each for
a missing, duplicate, substituted and stale row, and skips when its legacy `../registry` fixture or `data/` is absent. By hand, every
output in a temporary folder:

```sh
T=$(mktemp -d)
cp -Rp ../registry-protected "$T/registry" && mkdir "$T/foreign"
# packages.json names each registered package's manifest by its absolute path, and an invalidation on the copy writes
# an INVALIDATED marker beside it: point the copied rows into $T first, or the copy marks the live package
starter/.venv/bin/python - "$T" <<'PY'
import json, pathlib, sys
t = pathlib.Path(sys.argv[1]); p = t / "registry" / "packages.json"
rows = json.loads(p.read_text()) if p.is_file() else []
for row in rows:
    row["manifest"] = str(t / "foreign" / pathlib.Path(row["manifest"]).name)
p.write_text(json.dumps(rows, indent=2))
PY
S="barnhart2000 bodur2017 cordeau2006 fischetti1998 hoffman1993 nagy2015 stocksim2026 wang2019_lmts"
FORA_REGISTRY="$T/registry" starter/.venv/bin/python -B -m fora.submission snapshot $S --out "$T/snap.json"
FORA_REGISTRY="$T/registry" starter/.venv/bin/python -B -m fora.submission build $S --snapshot "$T/snap.json" --out "$T/pkg"
FORA_REGISTRY="$T/registry" starter/.venv/bin/python -B -m fora.submission verify "$T/pkg"
```

The build prints the eligible, fallback and last-resort counts apart (manifest `counts`), and flags every fallback
entry.

**Rebuild the existing package; never verify it.** `submissions/20261222-paired` predates task 6's binding of
fallback designations, and the starter's test left `runs/` and logs inside it. The new `verify` therefore fails it, and
run against the live registry it would invalidate its live registration. Take a fresh snapshot and build a new
package instead.

**Official Docker replays run separately.** Neither dry run calls Docker. A real run's C5 replays the one winner in
the official image on every public case, every required regression case and its fresh final suite. The fallback
ranking replays its leaders' public cases there. On Apple Silicon the amd64 image runs under emulation, so these
replays judge imports, crashes, memory kills, feasibility and output format, not speed. To replay a built package,
run the starter's `frontieror test --docker` (public instances under the sandbox's limits) on a copy of the package.
Its outputs would otherwise land inside the package and fail `verify`.

## Run layout

```
runs/<slug>/<run id>/
  state.json              the coordinator's state: incumbent, baseline, references, history of every decision
  log.txt                 the coordinator's log ([slug] prefixed); baseline.out / improve.out: process output
  calls.jsonl             every model call (role, model, messages, reply, usage; or error, with the usage and
                          "rejected" of a response that arrived but was not an answer; "truncated" if cut at the cap:
                          no code is ever taken from a cut reply); summaries report spent tokens apart from successful
                          calls, with "rejected_tokens"
  formulation.json        the latest reviewed formulation
  literature/             A1's literature dossier: dossier.json, dossier.md, retrieval.json (records and checks)
  a1/ a2/                 A1's formulations and method sources, A2's candidates; feedback-C1-<n>.json (A5's report)
  a5_private/             A5's kit (invariants, verifier, tiny and stress cases): never shown to authors
  reviews/C<k>-<n>.json   every review (written by A5; by the coordinator when A5 could not answer)
  reviews/C<k>-<n>.binding.json   the coordinator's binding: subject, author, reviewer, models, formulation
  solutions/<id>/         candidate.json, solve.py, reports and kept solutions per evaluation (C1-1, reference, ...)
  cases/train/ cases/adversarial/   A6's instances (TRAIN), witnesses, generator and records.json (knobs, measures, dimensions,
                                    bytes, checker and generator cost); rejected/records.json: why a draw was dropped
  cases/scale/            the scale ladder's tiers.json (target vs achieved dimensions, probes, growth, gaps) and the
                          revised scale generator with its cases, when a tier was missing (plan task 3)
  a5_private/suites/                A5's validation generators and draws (sealed; frozen in state/suites/<slug>/store.json)
  cases/a6/               A6's feature list (spec.json) and detector; cases/adversarial/: probes, outcomes, kept defeats
  coverage.json           features exercised per dataset, scale reached, witness rate, coverage gaps (counts only)
  evolution/ research/    the A3 and A4 searches (OpenEvolve output, certified modules)
  comparison.json         the head-to-head (anchor, B, H, H2.., C, HC): screen, full runs, reruns, gates, scores,
                          decisions and reasons (sealed case names stay in a5_private/comparison-sealed.json)
  release/                solve.py, release.json, docker.json of the released version; attempts/<n>/ per C5 run
state/releases/<slug>/       the release ledger: ledger.json (every verified version, lineage, events) and
                             v<N>/ (solve.py, release.json, evidence/, reviews/)
algorithms/<slug>/solve.py   the published solver: a copy of the ledger's current version (C5 PASS, won its head-to-head)
state/memory/*.jsonl         research memory shared across problems; state/memory_private/ (A5)
state/literature/            HTTP answer cache, pacing files and reusable dossiers (dossiers/<slug>-<hash>.json)
runs/summary-<time>.json     the summary of a fora.run invocation
```

`state.json` in brief: `status` (`released`, `verified`, `fallback`, `last-resort`, `rolled-back`, `no-solver`, `rescue-pending`; never `unresolved`), `fallback` (the guaranteed chain's choice: tier, hash, ranking, unresolved failures), `candidates` (every runnable candidate of the run), `kills` (watchdog), `clock` (`mode` standalone or paired, `budget_s`, `spent_s`,
`deadline`, `deadline_at`, `recovered`), `calls_used`, `formulation` (version, C0 decision, untested assumptions carried), `kit`
(counts and disclosed regression cases), `methods.tried`, `baseline` and `incumbent` (candidate id, origin,
method, path, verified, released, why), `verified` (earlier incumbents, for revert), `held` (candidates on
HOLD), `references` (the frozen baseline's objectives per case), `known` (kept solution paths), `cases`
(train and validation), `datasets` (every dataset's maker, purpose, cases and content hashes: train,
validation and adversarial_validation (A5's suites), adversarial, stress_c2, stress_c5 per release attempt), `suites` (open
suite ids, draws, freeze log), `coverage` (summary and gaps), `comparison`, `release` (the last passing C5 record), `releases` (every attempt),
`hypotheses` (A4 families kept out of the solver), `unresolved` (open issues, carried with whatever is submitted), `gate` (A2's feasibility-gate
cases), `repairs` (every failure-driven repair: failing cases, their sources, owner, attempts, outcome) and
`history` (every review and decision with its time, phase and reason).
