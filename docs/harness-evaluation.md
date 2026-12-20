# Eight-problem harness evaluation

19 December 2026 · Local testing round snapshot

**Keep the shared settings provisional.** The tests support changing how the harness recovers from failures and checks finalists. Too few fresh programs passed training to rank the 25 settings by solution quality across problems. The [Crew experiment](crew-tuning.md) covers one task and one generated population.

## What was tested

Before changing the architecture, we ran the existing search on all eight problems using saved model replies. Each reply reconstructed the exact executable in the revision 6 archive. All 12 public cases and 14 generated cases passed. Six tasks selected on their training results without using the configured shortlist. Only two had separate selection and blind cases.

The Mac ran the official Linux amd64 solver and checker images in separate Docker containers. The probes verified Python 3.14.7 and 3.12.14, two CPUs, 4 GiB memory, zero swap and no external network. The scaling and timing of this Mac under Rosetta can differ from the contest. The test used the saved round snapshot and produced no release receipt or upload.

## Fresh responses

GPU7 generated five independent designs per problem with the local Qwen2.5-Coder 32B model. Every prompt used the same search functions as the original harness. The five draws can reuse a prompt. All 40 response hashes differed. The model was a local diagnostic, so its acceptance rate does not estimate the performance of Astra.

| Problem | Design 1 | Design 2 | Design 3 | Design 4 | Design 5 |
|---|---|---|---|---|---|
| Vehicle Routing | Crash | Crash | Import | Crash | Import |
| Dial-a-Ride | Syntax | Crash | Crash | Crash | Crash |
| Facility Location | Import | Crash | Timeout | Crash | Import |
| Network Routing | Import | Crash | Crash | Import | Infeasible |
| Shuttle Scheduling | Crash | Crash | Crash | Timeout | Import |
| Orienteering | Crash | Crash | Infeasible | Passed | Growth check |
| Inventory Optimization | Crash | Import | Crash | Crash | Syntax |
| Crew Scheduling | Crash | Crash | Import | Import | Crash |

Each cell is the first training rejection or a pass on the whole training set. Ten responses used disallowed imports and two had syntax errors. Docker ran the other 28. The growth check rejected a route that still had a feasible profitable insertion. A crash here means a locally rejected proposal. No generated file was edited or sent to the contest.

The fourth Orienteering design was the sole survivor. It passed both selection cases, both blind cases and both public cases. Its slowest run took 59.59 of 60 seconds. A small timing change could cause a timeout. These 40 draws and the six additional checks on the survivor accounted for 58 solver runs in Docker, including rejected runs.

## Matched search settings

We replayed each initial allocation with shortlist sizes 1 through 5 on every task. Each setting had five proposal slots. We disabled repairs in this comparison to isolate the allocation. A slot after the initial designs called for an improvement when a parent existed. Only the fourth design on one problem ever provided a parent before the last slot. The one additional model-generated improvement failed a training case in Docker.

| Initial designs | Remaining slots | Problems with a selection winner before | After | Requests used before | After |
|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 0 / 8 | 1 / 8 | 8 | 40 |
| 2 | 3 | 0 / 8 | 1 / 8 | 16 | 40 |
| 3 | 2 | 0 / 8 | 1 / 8 | 24 | 40 |
| 4 | 1 | 1 / 8 | 1 / 8 | 33 | 40 |
| 5 | 0 | 1 / 8 | 1 / 8 | 40 | 40 |

Each row applies to all five shortlist sizes. Request counts are the calls each strategy would use across the eight tasks. Identical requests shared responses at the same draw position. The 200 paired comparisons reused measured results only for matching sources, inputs, stages and time limits. They stopped at selection. The blind and public replay outcomes of the winner were excluded from the comparison.

The same program won every successful cell. No setting had two training survivors on the same problem. That leaves no evidence for choosing a particular shortlist size. The revised controller preserves the opportunity to find a late valid design, at the cost of more calls when the model repeatedly fails. Testing which allocation improves objectives requires fresh pools with several viable candidates per task and independent validation data.

## Repair and recovery

We also requested one repair per task for the first failed design, using only the actual training diagnostic or static rejection. None of the eight repairs passed. Two failed static checks, five crashed in training and one was infeasible. The full local experiment used 49 model calls on GPU7, including the 40 initial designs, eight repairs and one improvement.

For a separate recovery test, we supplied the archived Astra response as the next proposal after each failed design and repair. The revised search reached the archived proposal on all eight tasks. The recovered programs matched the original files byte for byte and passed all 26 checks again in Docker. This controlled test supplied a known working response. There is no automatic fallback to an archived program in the production harness. The final controller was also replayed against the recorded case results after the service and checker error handling tests.

## Controlled failure tests

We exercised the controller with all eight problem identifiers, their public case counts and optimization directions. The grid covered one through five initial designs and one through five training leaders, with five total proposal slots and zero repairs. These tests deliberately script the model responses and evaluation outcomes. A success means reaching the save step after final public verification in the simulation.

| Condition | Before | After |
|---|---:|---:|
| A single valid proposal, moved through all five positions | 600 / 1,000 | 1,000 / 1,000 |
| Training leader times out on recheck, another finalist passes | 50 / 200 | 200 / 200 |
| Training order reverses on the next evaluation | 200 / 200 | 200 / 200 |

The earlier search reached a sole valid proposal only when it appeared within the initial designs. Starting with one through five designs therefore produced 40, 80, 120, 160 and 200 successes respectively, each out of 200. The revised search reached 200 for every setting by spending otherwise unused slots. A search where every proposal fails can now spend the entire budget. The failure grid does not measure the quality of evolution.

In the timeout scenario the baseline ranked third and stayed on the shortlist. Across the 40 trials for each shortlist size, the revised harness checked 80, 120, 120, 160 and 200 finalists respectively. Top two and top three coincided because the baseline counted once. In the reversal scenario the public-only tasks averaged the two measurements and retained the baseline on a tie. The held-out tasks ranked only the selection set. The fifth-ranked design could win on held-out cases only with a shortlist of five. These constructed rankings illustrate the cost and coverage tradeoff.

Separately, a simulated timeout after an accepted design lost the candidate on all eight tasks before the change. All eight retained a usable candidate afterwards. Checker outages and incomplete reports triggered 16 unnecessary model requests across 16 incidents before the change and zero afterwards. Authentication failures and credential-bearing replies still stopped every affected job.

A second replay used the recorded Docker outputs for the eight archived programs and the real OpenEvolve adapter. We put the working response immediately after the ordinary starting designs and their repairs had failed. The previous search stopped on every problem after 30 requests across the batch. The revised search found the available program on all eight tasks, then used 17 parent selections across the batch. It made 72 simulated requests including duplicate replies, below the combined ceiling of 80. No extra model calls were made for this test.

## What changed

- Search spends remaining proposal slots on independent designs while the population is empty. The first successful design becomes a parent. Repeated executable sources, including earlier failures, skip duplicate training runs.
- Temporary model failures share the existing repair allowance. Rate limits stop further requests. The controller still checks every selected candidate. A broken checker or incomplete report aborts verification without sending infrastructure diagnostics to the model.
- All tasks record the baseline and unique training leaders. Multiple public-only finalists must pass a second run on the same inputs. The harness averages both objectives and runtimes per case before computing normalized scores. Repeated public cases measure stability only. A sole public finalist still needs final verification.
- A held-out failure cannot enter a repair prompt. A failed blind check or final replay blocks promotion. The release process still requires a separate Docker check of the exact archive.

## Reproduction

Run the regression tests from the project root.

```sh
starter/.venv/bin/python -m unittest -q smoke_harness main_track_checks
.venv/bin/python -m unittest -q
```

The local evidence under `runs/harness-evaluation/` is private and excluded from version control. The controlled comparisons use the same inputs on both sides. Case generation used seed `8293049127`. This random seed has no connection to the number of initial designs.

The following commands require those local records. They replay the controller without making model requests, executing candidate code or submitting an archive.

```sh
starter/.venv/bin/python -B runs/harness-evaluation/faults/grid.py after
starter/.venv/bin/python -B runs/harness-evaluation/faults/probe.py after
starter/.venv/bin/python -B runs/harness-evaluation/faults/service.py after
PYTHONPATH=. starter/.venv/bin/python -B runs/harness-evaluation/paired.py
PYTHONPATH=. starter/.venv/bin/python -B runs/harness-evaluation/audit.py
starter/.venv/bin/python -B runs/harness-evaluation/export.py
```

The paired results are in `runs/harness-evaluation/comparison.csv`. A missing winner means the search did not find an eligible candidate. The archive and response identities are recorded in `runs/harness-evaluation/audit.json`.
