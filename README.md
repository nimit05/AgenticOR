# AgenticOR

[Main-track architecture and rules](docs/main-track.md)

One [harness](harness.py) uses the statement, schemas and published checker for each problem. It requests a separate evaluation generator before planning, then a formulation, training generator, validator and competing solvers. These roles use isolated prompts on the same authorized model. It uses a metered model controller for generation and the published Docker checker for feasibility. The default adaptive controller runs in the starter environment. OpenEvolve is optional. No command below uploads a submission.

## Local setup and offline tests

The [pinned starter](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter/tree/5ba3093645b17d9994fcc24e4990073f5809392b) supplies Python 3.14 and the sandbox toolkit. Run from the project root.

```sh
sh setup_starter.sh
starter/.venv/bin/python -B -m unittest -v smoke_harness adaptive_checks
```

For the optional OpenEvolve comparison and historical tests only, install the separate Python 3.12 environment.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
.venv/bin/python -B -m unittest -q
starter/.venv/bin/python -B -m unittest -q main_track_checks
```

## Test on a fresh problem set

The Docker smoke test uses a toy integer task, fixed test responses, the starter sandbox and a fixture checker. It needs existing image metadata under `data/image`. It spends no model budget. The live commands refresh public data using the local token and run the configured agent in a separate directory. They neither read existing solvers as parents nor change the current working algorithms.

```sh
sh mac-docker.sh --smoke
# The following commands make metered model requests.
sh mac-docker.sh --benchmark --problem barnhart2000 --pilot
sh mac-docker.sh --benchmark --all
```

The pilot allows two initial designs, one additional proposal and up to eight total requests. A full run uses [frontieror.toml](frontieror.toml). The report under `runs/benchmarks/<id>/report.json` lists the requested problems, model calls, public and blind measurements, solver hashes and Docker environment. Only a completed non-pilot run covering the current round can reach local release review.

```sh
# If a full run was interrupted, use its ID to resume after resolving the issue.
sh mac-docker.sh --benchmark --resume <id>
# For a completed full run, prepare and verify the review archive.
sh mac-docker.sh --release --benchmark <id>
sh mac-docker.sh runs/releases/<release-id>/submission.zip
starter/.venv/bin/python -B harness.py --replay runs/releases/<release-id>
```

Replace the bracketed IDs with the numeric directory names. Resuming rechecks settings, environment, current data and completed solver receipts. It restarts an unfinished problem within its remaining request allowance. The last command reconstructs the exact ZIP in memory from reviewed responses without contacting Astra. Keep the response bundle private. Only the ZIP contains submission files.

### Resume after solver request timeouts

When the first solver requests all time out, a full benchmark can recheck the saved plan, generator and validator before spending the remaining calls on that problem. This option makes metered requests after calibration. Check the account allowance first.

```sh
sh mac-docker.sh --benchmark --resume <id> --reuse-calibration <slug>
```

Use this only if the first job accepted all preparation replies on their first try (four in sealed mode, three in older benchmarks) and received no solver reply. Later jobs may contain only timeouts on the first preparation request. An earlier benchmark resumes with its recorded selection protocol. The resume checks the current round data, environment and completed receipts, then repeats preparation with the original seed in a new directory. The prompts, staged helper programs, cases, witnesses, negative examples and calibration results must match. A mismatch stops the run before generation. The new job records the source run and prompt and response hashes in `calibration-replay.json`.

All previous calls remain charged. There must be at least one remaining call. Only the named problem starts a search. Normal selection, blind and regression checks still apply. Other unfinished problems keep the benchmark incomplete. This option cannot be combined with recovery or used for a failed solver.

The solver stage can use GPT-6.2 Sol with an eligible GPT-6.3 Astra calibration. The replay record identifies the original model. New proposals and the solver receipt identify the model that actually wrote them.

### Recover a failed finalist

The default benchmark stops on a failed problem. Within an authorized account allowance, `--recover` permits one fresh search per problem after an unsuccessful candidate search or a failed blind or regression check. It can be used with `--all` or `--resume`. To pause after checking one problem, add `--until` and its slug.

```sh
sh mac-docker.sh --benchmark --resume <id> --recover --until <slug>
```

Recovery records the spent calls, failure class and original job in `runs/<slug>/recovery.json` inside the benchmark. The original calls remain charged. One new search can use at most `max_calls` additional requests. This never changes the weekly meter. A fresh plan, generator, validator and candidates must pass the entire pipeline. The failed source cannot win again. No blind measurements or regression inputs enter the prompts. A second failure, incomplete checks, validator disagreement or an account stop blocks further automatic recovery. A paused or incomplete run cannot produce a release.

For development, add `--keep-going` to a full benchmark or resume command to evaluate independent problems after a solver failure or a problem's local call limit. This can spend metered requests on the remaining problems. The benchmark records unresolved problems under `failed` in `report.json`, exits unsuccessfully if any remain and blocks release. Account limits, model outages, missing checks and changed inputs still stop the run. A resume rechecks completed receipts and skips their generation. The option has no effect on ZIP verification.

## Replay a saved ZIP on this Mac

Use the Apple silicon Mac with Colima, Docker CLI and Rosetta installed. Run from the project root. The first command downloads current public data using the local token. The second uses the saved eight-problem snapshot. Both pull the published Linux amd64 solver and checker images.

```sh
sh mac-docker.sh path/to/submission.zip
sh mac-docker.sh runs/crew-improvement/testing-revision4/testing-eight.zip --snapshot runs/testing-eight
```

The script starts the dedicated `frontieror` VM if needed. It uses 2 CPUs and 5 GiB of guest RAM, shares the project's `runs/` directory and leaves your default Docker context unchanged. Stop it after testing with `colima stop --profile frontieror`. On a Linux Docker host, use `starter/.venv/bin/python docker_replay.py path/to/submission.zip` with cgroup v2.

The replay reads the solver bytes from the ZIP. It verifies the Python and package versions, architecture and container limits, then runs all public cases, seven Crew cases and [six Vehicle Routing cases](docs/main-track.md#vehicle-routing-regression-checks) one at a time. Inspect `runs/docker-replays/<id>/report.json` and the linked logs. A failed check or a recorded portal error for an identical solver returns a nonzero exit code. Keep the original submission receipt, review manifest and results together under `runs/` for that check. The revision 4 example is expected to be rejected.

Replays are local diagnostics. They consume no attempts and cannot show whether hidden inputs will pass. Rosetta timing differs from native x86-64. The starter uses the host user's numeric ID and bind-mounted output, so the portal's user ID and 1 GB work quota can differ.

## Generate a competition candidate

1. Have Docker running with linux/amd64 support and access to the published images. Generated code is never run through the native runner by the configured agent.
2. For a new practice round, run `starter/.venv/bin/frontieror init` to refresh public data. Keep `FRONTIEROR_TOKEN` in the local ignored `.env` or the controller environment. Browser login replaces the account's previous token, including if an existing token is invalid. Skip the starter's OpenRouter prompt for this workflow.
3. Load the authorized controller environment with `FRONTIEROR_MODEL=gpt-6.3-astra`, `FRONTIEROR_MODEL_URL=http://127.0.0.1:8317/v1/chat/completions` and the matching `FRONTIEROR_MODEL_KEY`. The benchmark also needs this environment. The meter checks the account before and after each request. Use only an authorized provider. The model receives the problem specification, parent programs and bounded training feedback.

For the extension authorized on 21 December 2026, use `FRONTIEROR_MODEL=gpt-6.2-sol` on the same metered controller. Only Sol may use the interval from 49% to 59%. The extension is already applied and expires at 09:26 IST on 22 December. Check the persisted usage first. Overlapping usage stays charged after expiry.

```sh
starter/.venv/bin/frontieror find-algorithms --docker fischetti1998
starter/.venv/bin/frontieror test --docker fischetti1998
```

Omitting the slug in the first command starts jobs for every downloaded problem without an existing algorithm. Use `--force` for deliberate regeneration. Default budgets are in [frontieror.toml](frontieror.toml). Each accepted solver goes to `algorithms/<slug>/solve.py`. Keep the associated `runs/<slug>/generation/` records and `verified.json`. Changes to code, inputs or the execution environment require fresh verification. Never manually change solver code.

## Keep verified solvers across revisions

The project has one generation entry point, `harness:find_algorithm`. Each problem has its own winner and generation receipt. A targeted `--force` search checks the existing source, accepted response and problem fingerprint before asking for new proposals. The [controller](adaptive.py) evaluates the existing solver and new finalists on the same generated selection cases twice. It uses the same runner and time limits for every candidate.

The default [sealed comparison](tournament.py) freezes three ordinary and two adversarial inputs before solver generation. Training data guides search. Only the five unseen cases count toward replacement, with 70% of the weight on ordinary cases and 30% on adversarial cases. Two repeats run in opposite order. A challenger must improve both the ordinary and combined averages beyond measured variation, avoid a loss of more than 5% on any matched case and leave 5% of the time limit unused. Ties keep the incumbent and its receipt. A missing measurement, checker disagreement or failed incumbent check stops replacement. Only the winner sees the blind inputs.

A fresh design receives no incumbent source. When an incumbent and enough requests are available, the last proposal improves that source separately. The harness checks for a concurrent replacement under a publication lock before saving. See [the evaluation protocol](docs/main-track.md#how-a-solver-reaches-review) for the scoring formula and limits of the evidence.

For historical projects, `incumbents.restore` seeds an empty problem from the saved Astra response, original ZIP and a matching successful Docker replay. The archive, response and report stay under private `runs/` storage. The harness checks previous portal failures for that solver and records the evidence hashes. Fresh release checks still apply. A different problem fingerprint requires a fresh generation record.

The release manifest maps each slug to a generation run and a file hash. The ZIP contains only the standalone solver files. Keep the harness, configuration, source history and measurements together for a separate workflow review.

## Compare search settings

The default `controller = "adaptive"` uses the same settings and prompts for every problem. Set `controller = "openevolve"` to use the Python 3.12 parent sampler with the same planning, evaluation and selection logic. Per-problem overrides are disabled in both modes. The earlier specialized workflow remains available for historical tests under `legacy` with its older settings.

| Setting | Effect |
|---|---|
| `selection` | `sealed` uses an independent evaluation generator and a single-use comparison. Earlier checkpoints keep the original paired protocol. |
| `max_calls` | Per-search request cap across planning, helper generation, proposals, retries and repairs. A new sealed run requires at least five calls. The optional recovery search has the same cap. The account meter can stop requests sooner. |
| `seeds` and `iterations` | Initial independent approaches followed by adaptive proposal slots. Failed designs leave later slots available for recovery. |
| `patience` | Stop after this many consecutive slots without a training gain once the proposed families have been explored. A scheduled incumbent branch still runs. |
| `repairs` | Maximum additional attempts per artifact or proposal. |
| `shortlist` | Training leaders to compare alongside the first feasible design. At a quality tie on the cutoff, also keep the fastest candidate from each unrepresented approach. |

The [earlier eight-problem evaluation](docs/harness-evaluation.md) and [Crew calibration](docs/crew-tuning.md) describe the previous workflow. A comparison of controller quality needs repeated runs on matched instances with the same model budget. Each independent benchmark draws new synthetic cases. Comparing raw objectives across different cases would misstate the result.

## Weekly Codex budget

For a signed-in Codex account used through CLIProxy, initialize the meter on the controller once. Running initialization again preserves the existing cutoff.

```sh
python3 codex_budget.py --init
python3 codex_budget.py
```

The harness serializes calls to port 8317 or the configured `CLIPROXY_BASE_URL`. It reads the Codex weekly meter before and after each call. The first window allows a 10 percentage point increase from initialization. Subsequent windows stop at 10% used. An explicitly authorized `python3 codex_budget.py --extra-points 10` sets a further ten points for the current window only. The same value does not stack on repeated calls. The recorded starting usage, peak and reset date are preserved. Use `--extra-points 0` to remove the extension. The meter includes other activity on that account. A request in progress or delayed meter updates can overshoot the cutoff. This guard covers the harness only. Direct requests to CLIProxy and other Codex clients are outside its control.

The controller stores an account fingerprint, starting percentage, peak reading and reset time under `~/.local/state/frontieror/`. Missing or invalid readings and account changes stop generation. Existing accepted candidates still go through normal selection and validation. The account used by CLIProxy must match the signed-in Codex CLI.

## Prepare a local review archive

```sh
# On the configured Mac
sh mac-docker.sh --release
# On a Linux Docker host
starter/.venv/bin/python release.py
```

Both commands use the authenticated read API, refresh public problems in temporary storage, check the round and quota, verify source history, reject known failed solvers and repeat all public tests and the Crew and Vehicle Routing regression tests in Docker. Missing problems block preparation by default. Only add `--acknowledge-missing` after reviewing the zero scores for omitted problems. A successful run writes `runs/releases/<id>/submission.zip` and `review.json`, including image IDs, measured limits and test results.

After an exact ZIP replay, `release.audit_replay(root, release_folder, replay_folder)` checks both reports and the on-disk checker evidence. Pass the root project and the two directory paths. It returns the verified ZIP bytes without uploading. A timed solver can return different costs on each pass. The replayed solution must match its own checker result.

Follow the [team review checklist](docs/main-track.md#human-review-before-any-upload). The upstream starter's direct submit command bypasses these checks. Review and retain the exact ZIP and select Python 3.14 with no extra packages. Preparing a ZIP consumes no submission quota.

## Historical pilot

```sh
.venv/bin/python experiment.py --iterations 16
```

This tunes two constants of a fixed heuristic on tiny synthetic cases. The default provider samples random proposals. Optional `--model` uses `OPENAI_API_KEY` and can incur charges. Reports and `pilot.py` stay under `runs/<id>/`. The pilot no longer creates a competition ZIP or exports into the agent. Older `practice.zip` files are excluded. Never submit them.
