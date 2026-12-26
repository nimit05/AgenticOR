# A5 generator quality and fresh scoring confirmation

**Passed on 27 December.** The matched mean got **31 of 43** portal comparisons right (72.1%),
three above the predeclared threshold. The [previous medium draw](SCORING-AUDIT.md) got 20 right.
The [matched pilot](PILOT.md) launched on separate draws from the verified generators.

| Problem | Right | Tied | Wrong | Distinguishing cases out of 12 | Local top group |
| --- | ---: | ---: | ---: | ---: | --- |
| Barnhart | 3 | 0 | 2 | 5 | Best |
| Bodur | 1 | 0 | 1 | 7 | Mixed |
| Cordeau | 3 | 0 | 0 | 11 | Best |
| Fischetti | 4 | 0 | 0 | 12 | Best |
| Hoffman | 3 | 3 | 1 | 2 | Mixed |
| Nagy | 4 | 0 | 1 | 12 | Best |
| StockSim | 13 | 0 | 2 | 12 | Best |
| Wang | 0 | 0 | 2 | 6 | Miss |
| **Total** | **31** | **3** | **9** | **67 / 96** | **5 best, 2 mixed, 1 miss** |

The local top group includes every solver within 0.0002 of the highest local score. “Best” means all
members shared the highest supplied portal score. A mixed group includes a weaker submission as well.
Wang missed the portal winner entirely. Its December 20 version scored 0.98460 locally, below December 19
(0.98622) and December 24 (0.99317), despite producing feasible answers on all 12 cases.

The 34 solvers produced 406 checker-accepted outputs and two measured crashes on Hoffman. Both crashes
were signal 11 from the same program. These two cases accounted for all of Hoffman's separation.
There were no missing measurements or checker failures. A separate calculation from the raw objectives
reproduced all 34 matched means to their stored precision and the same 31/3/9 result.

The [recorded results](../benchmarks/quality-20261227.json) bind the manifest and result digests.
This is a fresh test of the same submissions and supplied portal scores. The draws, requests and
generators changed together. A single pass cannot isolate the contribution of the new check or
establish that the score will transfer to unseen solvers. Keep the incumbent protections in force.

A5 checks a validation draw before any submitted solver sees it. This is an input check. An instance
can have alternative feasible answers and still be easy for every solver. The independent scoring
confirmation measures that distinction.

## Production behavior

[The A5 checker](../fora/agents/a5_checker.py) runs [the assessment](../fora/generator_quality.py)
in both combined verifier sessions and when the pilot freezes a neutral evaluation. A new generator
receives specific repair feedback within its existing budget. The selected attempt is checked again.
A reused generator gets the same checks on each fresh draw. A rejected batch returns no cases and
records the reason in the private draw information. The existing caller controls how many redraws
are allowed. A rejected generator produces no failure against a candidate.

Public feasibility checks, individual solver scores, the standalone paired control, final stress draws
and the ordinary/adversarial weights are unchanged. The assessment reads inputs and checked witnesses.
It has no access to solver results or portal scores.

For each ordinary or adversarial batch, A5 checks for a verified witness objective on each returned
input and duplicates after ignoring common seed and identifier fields. It checks that realized size
varies across three or more measured inputs. At least half the structurally inspected inputs must
meet the corresponding condition below.

| Problem | Realized size | Evidence of competing choices |
| --- | --- | --- |
| Barnhart | Commodities | At least 10% of sampled demands have two capacity-feasible physical paths. A bounded detour search examines up to 48 demands and six arcs per first path. |
| Bodur | Customers | Multiple facilities with distinct opening costs |
| Cordeau | Users | Multiple vehicles and differing time windows |
| Fischetti | Cities | Positive time budget and differing positive prizes |
| Hoffman | Covered legs | Two selected rotations can be replaced by two other rotations covering exactly those legs at a different cost, within the base-hour bounds. |
| Nagy | Customers | At least 1% of sampled pairs are jointly compatible and at least 1% incompatible on aggregate delivery and pickup capacity. |
| StockSim | Item-days | Demand varies and some item has different regular and express costs. |
| Wang | Passengers | Multiple active arrival times and at least 25% of passengers have more than one route option for their stop. |

These cutoffs are engineering heuristics. The path and load samples are bounded, and route availability
does not prove that a whole schedule is feasible. The published checker still validates the supplied
witness. Inputs over 64 MiB get byte identity and witness checks without a second large JSON expansion.
Unknown schemas use generic checks. The status is `basic` when no problem-specific signal was inspected.

## Frozen December 27 experiment

The [draw script](../benchmarks/quality_draw.py) reuses the two archived A5 generator families on fresh
seeds with no model calls. It allows four whole-batch attempts, starting with draw 21. All 32 batches
passed on draw 21. Each problem has four ordinary and two adversarial cases from each family. All
96 cases have a 60-second solver limit. The panel was frozen before the first solver evaluation.

Adjustments to the copied generators and requests for this experiment were made before measurement.

- Barnhart uses denser networks to create viable alternatives. Every input had at least 28% of sampled
  demands with a second capacity-feasible route.
- Both Hoffman generators from the Opus family gained pairs of alternative rotations preserving the
  covered legs and total base hours. Across both families the check found 6 to 2,073 feasible exchanges
  per case. This count includes overlapping exchanges that cannot necessarily be used together.
- Nagy uses explicit customer counts from 90 to 275. The Opus adversarial witness now delivers before
  picking up at the same location when the two visits are consecutive. This removes a forbidden arc
  and never increases the intermediate load.
- Wang varies density and tightness. The realized inputs span 5 to 20 active arrival times and demand
  equivalent to about 0.89 to 9.79 full fleet loads.
- The other four problems retain the earlier medium knob schedule with fresh seeds.

The [runner](../benchmarks/quality_confirmation.py) checks 34 full solver hashes, 12 inputs per problem,
checker and generator files, saved witnesses and the original label cohort. It compares input file
digests with the public inputs and both earlier draws. It records the manifest digest with each solver's
results. The comparison uses the production matched mean on all inputs, with one run per solver and
input. Scores within 0.0002 tie. Portal pairs at least 0.0004 apart count. Ties remain in the denominator.
The threshold is **28 correct out of 43**. Missing or unmeasured evidence cannot pass.

The frozen manifest digest is `7d329854e8b05c17c2af7d74f072f059c8cb5f797b0698ddc4876d42dba6ef83`.
Local evidence lives in `state/scoring-quality-20261227/`. The original inputs and the supplied portal
scores stay in `state/scoring-20261226/`. To verify the completed experiment from this worktree, run

```sh
starter/.venv/bin/python -B -m benchmarks.quality_confirmation compare
```

The command writes `comparison.json` and exits with 0 for pass, 1 for a missed threshold, or 2 for
unmeasured evidence. A missing or altered file raises an error. The benchmark has no pilot launch,
model, publication or registry-write step. A passing score would still leave the pilot under manual control.
