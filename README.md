# AgenticOR

## FrontierOR orienteering pilot

Local Main-track prototype for [fischetti1998](https://frontieror-challenge.com/problems/fischetti1998).
Run from this directory with Python 3.12.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
.venv/bin/python experiment.py --iterations 16
.venv/bin/python -m unittest -v
```

Each run creates a timestamped directory under `runs/` with OpenEvolve logs, a report and a single-problem practice archive. Nothing is uploaded. Tests include a CLI round trip on the latest locally generated archive. Only run tests on archives you trust.

## Design

The solver chooses a feasible triangle then inserts cities by prize divided by a power of adjusted incremental distance. OpenEvolve proposes two numeric parameters. The offline provider samples independent proposals and ignores feedback. This exercises the pipeline and supplies a random search control. For a feedback-driven run, set OPENAI_API_KEY in your environment and pass --model with a supported OpenAI model name. That option sends prompts to the API and can incur charges.

The evaluator extracts bounded numbers and passes them to the fixed solver. Export also uses the fixed template. The workflow does not execute proposed source as a solver. Arbitrary code evolution would need separate isolation.

Thirty synthetic Euclidean cases of 7–11 cities drive selection. Thirty other cases measure the selected candidate once per run. Each score is the average fraction of exact optimal prize, computed using subset dynamic programming. Treat a repeatedly consulted holdout as validation and generate fresh cases for final evaluation.

The practice archive always contains the training winner, even if it regresses on the holdout. Check report.json before use. The solver assumes a feasible depot triangle exists, which can fail on nonmetric inputs. Triangle search is quadratic and has no timeout guard. The local checker and tests do not reproduce the official checker or resource limits. Official public instances and large stress cases remain to be tested.

## Official starter integration

Run from the project root after setting up the Python 3.12 environment above.

```sh
sh setup_starter.sh
starter/.venv/bin/python smoke_harness.py
```

The setup script pins the [official starter](https://github.com/Alpha-Z-Pte-Ltd/frontieror-challenge-starter/tree/5ba3093645b17d9994fcc24e4990073f5809392b) in starter/ and installs its frozen Python 3.14 environment. Keep the current directory at the project root so the CLI uses our frontieror.toml. The offline test uses the toolkit's native runner, a local schema, three synthetic cases and a temporary algorithms directory. It checks the saved solver independently and tests rejection of invalid output.

For authenticated practice, set FRONTIEROR_TOKEN in the project's ignored .env or use browser login. Browser login replaces the current account API token and can also be triggered by an invalid token. Skip the OpenRouter prompt for this agent.

```sh
starter/.venv/bin/frontieror init
starter/.venv/bin/frontieror find-algorithms fischetti1998
starter/.venv/bin/frontieror test fischetti1998
```

The configured agent runs the Python 3.12 experiment in a subprocess. It tests the selected standalone solver on all downloaded public instances via tools.test and calls tools.save only after success. The solver already has its own CLI, so the toolkit loader is disabled. The official checker runs when published. Look for checker=True in the agent log. The resulting file is algorithms/fischetti1998/solve.py. The experiment's practice.zip is a separate diagnostic artifact created before harness validation.

Only fischetti1998 is supported. The CLI skips existing algorithms unless you explicitly add --force to find-algorithms. The default runner is native. Use --docker with Docker installed for sandbox resource limits. None of these commands submits an entry.
