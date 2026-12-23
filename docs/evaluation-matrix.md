# Evaluation matrix (implementation plan task 14) — for tests and pilot review

These are **experiment hypotheses** for the benchmark problems, kept here and in test fixtures only. Production logic
stays generic: nothing under `fora/` names a benchmark or a problem. Every row below is reached through the generic
machinery: A1's strategy plan (families, requirement ids, coupling constraints; `fora/strategy.py`), A3's ALNS
operators (`fora/alns.py`), A4's decomposition proposal (`fora/relaxation.py`), the hybrid (`fora/hybrid.py`) and the
five-variant development ablation (`fora/ablation.py`). A reviewer uses the table to judge whether a run tried the
experiment the plan expected and what its development evidence says; no row is ever fed to a model, a schedule or a
selection.

## Regression inputs: the plan's counts and the counts at launch

The plan names the reviewed registry's regression inputs: 2 Cordeau, 5 Hoffman, 4 Wang and 1 StockSim, of which the
original seven restored cases are a subset. Recompute them at launch and include additions:

```sh
starter/.venv/bin/python -B -m fora.registry counts            # every problem key, read-only
starter/.venv/bin/python -B -m fora.registry counts --json SLUG
```

`fora.registry.regression_counts` reports, per problem key, the number of regression cases the key REQUIRES (never
fewer than ever recorded: the seal, the index and the history's additions), the index rows, the RESTORED cases (rows
`fora.registry.restore_failures` wrote: their expected `why` starts with "restored regression"), the other additions
(A6 defeats and later disclosures) and the evidence state. Every paired run records its problem's counts at launch in
`budget.json` `"regressions"` (fora.paired.declare_budget).

Recomputed on 23 December 2026 from a disposable copy of the live registry (`tests/test_regression_counts.py`, which
repoints the copy's `packages.json` manifests into its temporary folder first, then compares with the plan):

| Problem key | Plan | Required now | Restored | Other additions | Evidence |
|---|---:|---:|---:|---:|---|
| cordeau2006 `aaafbf1be335cea7` | 2 | 2 | 2 | 0 | verified |
| hoffman1993 `10c99fac2988009f` | 5 | 5 | 3 | 2 | verified |
| wang2019_lmts `0531a37625928dca` | 4 | 4 | 2 | 2 | verified |
| stocksim2026 `cf6877ab8b4a1807` | 1 | 1 | 0 | 1 | verified |
| barnhart2000, bodur2017, fischetti1998, nagy2015 | 0 | 0 | 0 | 0 | empty |

Every key above is its problem's current key (the CLI marks it "(current)" when the problem data is present); the CLI's
total on the copy: 12 required, 7 restored, over 8 keys.

The four counts match the plan; the restored cases total 7 (Cordeau 2, Hoffman 3, Wang 2), the plan's "original seven
restored cases", a subset of the 12. StockSim's one case is an A6 defeat, not a restored failure. A later run that adds
regressions shows them in the "Required now" column and in its `budget.json`.

## The matrix

The first four columns are the plan's (task 14). "Generic route" says which framework mechanism carries the
experiment; "Ablation reading" says which `development/<line>/ablation.json` contribution answers it
(`contributions`: `moves` fixed vs parent, `adaptation` ALNS vs fixed, `pricing` relaxation vs parent, `combination`
hybrid vs the stronger of ALNS and relaxation). "Offline coverage" names the fixture that exercises the mechanism
without the benchmark.

| Problem | Feasibility or quality target | ALNS experiment | Relaxation experiment | Generic route | Ablation reading | Offline coverage |
|---|---|---|---|---|---|---|
| Wang | Serve every passenger within release, fleet, capacity, route and departure constraints. Reproduce both high-route failures and the two later regressions. Capture the first path to an empty trip list. | Remove costly departure windows, destinations or trips, then reinsert demand and validate vehicle reuse. | Price fleet occupancy or passenger assignment, then reconstruct a legal schedule. | Plan `alns` (or `hybrid` with fleet occupancy as the coupling requirement); A2's ALNS contract point B (missing mandatory decisions first) is the empty-trip-list path; the 4 regression inputs are blocking development cases | `moves`, then `first_feasible_delta_s` of `pricing` (time to feasibility) | toypdp (linked decisions, infeasible start) |
| Cordeau | Pass both 144-request cases and fresh tight windows. Check pickup order, ride time, service times, capacity and duration. Recovery must scale beyond small instances. | Repair unassigned pairs first, then improve with regret insertion and ejection chains. | Price assignment across vehicles and recover complete feasible routes. | Plan `alns`; contract point B removes and reinserts linked pickup and delivery pairs together; A6's scale ladder supplies the large cases | `moves` and `adaptation`; worst case on the 2 regression inputs | toypdp, toypdpmax (`tests/fixtures/alns/pdp_alns.py`) |
| StockSim | Replay the 16-day, 52-item tree. Check all histories, nonanticipativity, lead times, cold capacity, express quotas, runtime and serialized size. | Reoptimize a subtree or supplier group and replay every affected descendant. | Price shared cold space and supplier capacities. Compare with the archived cold-space pricing heuristic. | Plan `decomposition` or `hybrid` with cold space and supplier capacity as coupling requirements; the archived heuristic competes as a historical version, never as training input | `pricing`; output size and runtime from the ablation summary | none (no fixture: a pilot-only check) |
| Barnhart | Preserve path continuity, rejection semantics, unsplittability and arc capacities. | Reroute rejected commodities and users of congested arcs. | Test arc pricing first, then use the hybrid. | Plan `decomposition` first (arc capacities coupling), then `hybrid` | `pricing`, then `combination` | toyumcf: `tests/fixtures/relaxation/umcf_lagrangian.py`, `tests/fixtures/hybrid/umcf_hybrid.py`, the contested instance |
| Hoffman | Cover every leg exactly once. Enforce optional base constraints. Include 480 legs with 23,920 rotations and 960 legs with 88,000 rotations, plus independent cases without base constraints. | Remove conflicting rotations and repair rare or uncovered legs with a restricted exact-cover solve. | Use unrestricted coverage prices to rank rotations. Restore exact partitioning and base limits. | Plan `hybrid` with exact cover as an equality coupling requirement (free multipliers); the 5 regression inputs must pass before the line is restored | `combination`; verified gaps only from proved claims | set-partitioning checks in `tests/test_relaxation.py` |
| Nagy | Keep each delivery and pickup intact and check capacity along the whole route. Validate checker resource usage. | Remove route segments and reconsider separate pickup and delivery visits. | Price request-service coupling if the remaining routing problem is tractable. | Plan `alns`; checker resources are monitored apart (plan task 3) | `moves`, `adaptation` | toypdp |
| Fischetti | Maintain one connected depot tour within the travel budget. Maximize collected prize. | Replace low-value segments and reinsert profitable visits. | Price the time budget and restore a valid tour. | Plan `alns` (maximization: direction-correct rewards) or `decomposition` with the time budget as the coupling requirement | `moves`; `pricing` | toypdpmax (maximization, optional requests) |
| Bodur | Keep one opening decision across all scenarios and feasible transport in each. | Change facilities and repair allocations in affected scenarios. | Relax scenario agreement or capacity coupling and recover common openings. | Plan `decomposition` with scenario agreement (equality coupling) or capacity; contract point B's linked decisions keep every scenario copy of an opening together | `pricing` | none (no fixture: a pilot-only check) |

## Pilot review checklist

For each problem of a measured pilot (plan task 15 step 4), read from the run folder:

1. `budget.json` `regressions`: the counts at launch against the table above, additions included.
2. Each track's `state.json` `paired.lines.<line>.strategy`: the variant the search followed and why (a control when a
   family was disabled or the parent had no safe edit boundaries).
3. `paired.lines.<line>.variants`: B, H, C, HC, R and HR, each skipped one with its reason; HR exists only after the
   unpriced ALNS body passed every development gate and R was measured.
4. `development/<line>/ablation.json`: the five variants on matched development cases and seeds, each method's
   contribution, verified gaps; `paired.lines.<line>.ablation.frozen`: the nominee frozen with the ablation's digest
   before the common comparison opened.
5. The common comparison (`paired.json`) never contains an ablation: nominees are not tuned again once validation is
   open.

Separate simulated tests, local measurements and competition results when reporting (plan task 15, completion report).
