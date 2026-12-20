# AgenticOR

[Main-track architecture and rules](docs/main-track.md) · [Diagram](docs/main-track.svg)

The competition agent asks a model to write complete Python solvers, checks them in Docker, and uses OpenEvolve to choose parents for further model-generated revisions. The separate Orienteering experiment remains a local diagnostic. No project command below uploads a competition entry.

## Local setup and offline tests

Run from the project root. The [pinned starter](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter/tree/5ba3093645b17d9994fcc24e4990073f5809392b) and its toolkit stay unchanged.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
sh setup_starter.sh
.venv/bin/python -m unittest -v
starter/.venv/bin/python -m unittest -v smoke_harness main_track_checks
```

The starter uses Python 3.14. The Python 3.12 environment runs OpenEvolve. Offline tests use a trusted native fixture, simulated model replies and simulated Docker and portal results. They require no account or GPU.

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
3. Configure `FRONTIEROR_MODEL` with your model ID and `FRONTIEROR_MODEL_URL` with a full chat completions endpoint over HTTPS or loopback HTTP. Set `FRONTIEROR_MODEL_KEY` only if needed. Use a provider authorized to process competition material. The model receives the problem specification, previous code and bounded development feedback. External calls can incur charges. No provider is selected by default.

```sh
starter/.venv/bin/frontieror find-algorithms --docker fischetti1998
starter/.venv/bin/frontieror test --docker fischetti1998
```

Omitting the slug in the first command starts jobs for every downloaded problem without an existing algorithm. Use `--force` for deliberate regeneration. Default budgets are in [frontieror.toml](frontieror.toml). Each accepted solver goes to `algorithms/<slug>/solve.py`. Keep the associated `runs/<slug>/generation/` records and `verified.json`. Changes to code, inputs or the execution environment require fresh verification. Never manually change solver code.

## Keep verified solvers across revisions

The project has one generation entry point, `harness:find_algorithm`. Each problem has its own winner and generation receipt. A targeted `--force` search checks the existing source, accepted response and problem fingerprint before asking for new proposals. The [comparison code](incumbents.py) then tests the existing solver and the strongest new finalist twice each in the same Docker runner. Crew uses separate generated cases with 13,000 and 45,000 rotations at up to 60 seconds. Other problems use their public inputs.

Each repeat averages direction-aware objective ratios across the matched inputs. A challenger must match or beat the incumbent on both repeat averages and improve on at least one. Exact ties retain the incumbent, even if the challenger ran faster. A missing result, changed input, failed checker or failed comparison stops replacement. Only the frozen winner proceeds to blind evaluation where applicable. The workflow preserves the old solver and its original receipt when it wins.

For historical projects, `incumbents.restore` seeds an empty problem from the saved Astra response, original ZIP and a matching successful Docker replay. The archive, response and report stay under private `runs/` storage. The harness checks previous portal failures for that solver and records the evidence hashes. Fresh release checks still apply. A different problem fingerprint requires a fresh generation record.

The release manifest maps each slug to a generation run and a file hash. The ZIP contains only the standalone solver files. Keep the harness, configuration, source history and measurements together for a separate workflow review.

## Compare search settings

`seeds` sets the initial number of independent designs and `iterations` budgets subsequent proposals. The default is two plus three. [Crew calibration](docs/crew-tuning.md) selected one plus four for Crew only. If all initial designs fail, search spends the next available slot on another design until it has a parent or exhausts the budget. Evolution starts as soon as a parent exists after the initial phase. Each slot permits one repair by default. The random seed in `job.json` controls the synthetic inputs independently of these counts.

Every problem shortlists the top `shortlist` training leaders plus the first successful design, counting each once. A size of one gives one finalist if the baseline leads and two otherwise. The generation folder records the effective settings in `job.json`, the proposal phase in each attempt, and the finalists and comparison method in `shortlist.json`.

| Method | How the winner is checked |
|---|---|
| `holdout` | Crew and Orienteering have separate selection sets. Only the winner reaches the blind set. |
| `public_repeat` | With multiple finalists and public data only, repeat every public case for each finalist. Drop failures and average each survivor's two measurements per case before ranking. This checks repeatability on known inputs. |
| `single_finalist` | If only one finalist remains on a public-only task, its mandatory final replay supplies the second check. |

Every winner still needs a fresh final public check before saving. A failed checker or incomplete report stops the job. A transient model error can use the current slot's repair allowance to retry the identical request. Exhausted retries or a rate limit stop new requests while leaving accepted candidates eligible for the remaining checks. Authentication errors and credential exposure abort the job.

The [eight-problem harness evaluation](docs/harness-evaluation.md) separates tests of recovery and shortlist behavior from comparisons of solver quality. The shared counts remain provisional.

Use an `[agent.overrides.<slug>]` table in [frontieror.toml](frontieror.toml) to change a problem's settings independently. Unspecified values inherit the global settings. Keep `seeds + iterations` constant when comparing how to allocate a fixed number of proposals.

The [Crew calibration analysis](tune_crew.py) replays saved, matched development measurements without calling a model or executing any solver. The local records stay under ignored `runs/`.

```sh
starter/.venv/bin/python tune_crew.py runs/crew-tuning/development.json
starter/.venv/bin/python tune_crew.py runs/crew-tuning/confirmation-input.json --confirm runs/crew-tuning/grid.json
```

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

Follow the [team review checklist](docs/main-track.md#human-review-before-any-upload). The upstream starter's direct submit command bypasses these checks. Review and retain the exact ZIP and select Python 3.14 with no extra packages. Preparing a ZIP consumes no submission quota.

## Historical pilot

```sh
.venv/bin/python experiment.py --iterations 16
```

This tunes two constants of a fixed heuristic on tiny synthetic cases. The default provider samples random proposals. Optional `--model` uses `OPENAI_API_KEY` and can incur charges. Reports and `pilot.py` stay under `runs/<id>/`. The pilot no longer creates a competition ZIP or exports into the agent. Older `practice.zip` files are excluded. Never submit them.
