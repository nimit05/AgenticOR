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

## Generate a competition candidate

1. Have Docker running with linux/amd64 support and access to the published images. Generated code is never run through the native runner by the configured agent.
2. For a new practice round, run `starter/.venv/bin/frontieror init` to refresh public data. Keep `FRONTIEROR_TOKEN` in the local ignored `.env` or the controller environment. Browser login replaces the account's previous token, including if an existing token is invalid. Skip the starter's OpenRouter prompt for this workflow.
3. Configure `FRONTIEROR_MODEL` with your model ID and `FRONTIEROR_MODEL_URL` with a full chat completions endpoint over HTTPS or loopback HTTP. Set `FRONTIEROR_MODEL_KEY` only if needed. Use a provider authorized to process competition material. The model receives the problem specification, previous code and bounded development feedback. External calls can incur charges. No provider is selected by default.

```sh
starter/.venv/bin/frontieror find-algorithms --docker fischetti1998
starter/.venv/bin/frontieror test --docker fischetti1998
```

Omitting the slug in the first command starts jobs for every downloaded problem without an existing algorithm. Use `--force` for deliberate regeneration. Default budgets are in [frontieror.toml](frontieror.toml). Each accepted solver goes to `algorithms/<slug>/solve.py`. Keep the associated `runs/<slug>/generation/` records and `verified.json`. Changes to code, inputs or the execution environment require fresh verification. Never manually change solver code.

## Weekly Codex budget

For a signed-in Codex account used through CLIProxy, initialize the meter on the controller once. Running initialization again preserves the existing cutoff.

```sh
python3 codex_budget.py --init
python3 codex_budget.py
```

The harness serializes calls to port 8317 or the configured `CLIPROXY_BASE_URL`. It reads the Codex weekly meter before and after each call. The first window allows a 10 percentage point increase from initialization. Subsequent windows stop at 10% used. This includes other activity on that account. A request in progress or delayed meter updates can overshoot the cutoff. This guard covers the harness only. Direct requests to CLIProxy and other Codex clients are outside its control.

The controller stores an account fingerprint, starting percentage, peak reading and reset time under `~/.local/state/frontieror/`. Missing or invalid readings and account changes stop generation. Existing accepted candidates still go through normal selection and validation. The account used by CLIProxy must match the signed-in Codex CLI.

## Prepare a local review archive

```sh
starter/.venv/bin/python release.py
```

This uses the authenticated read API, refreshes the public problems in temporary storage, checks the current round and quota, verifies source history and repeats all public tests in Docker. Missing problems block preparation by default. Only add `--acknowledge-missing` after reviewing the zero scores for omitted problems. A successful run writes `runs/releases/<id>/submission.zip` and `review.json`.

Follow the [team review checklist](docs/main-track.md#human-review-before-any-upload). The upstream starter's direct submit command bypasses these checks. Review and retain the exact ZIP and select Python 3.14 with no extra packages. Preparing a ZIP consumes no submission quota.

## Historical pilot

```sh
.venv/bin/python experiment.py --iterations 16
```

This tunes two constants of a fixed heuristic on tiny synthetic cases. The default provider samples random proposals. Optional `--model` uses `OPENAI_API_KEY` and can incur charges. Reports and `pilot.py` stay under `runs/<id>/`. The pilot no longer creates a competition ZIP or exports into the agent. Older `practice.zip` files are excluded. Never submit them.
