# The matched pilot

`fora/pilot.py` compares the paired runner (control) with the combined mode on the same problems, budget and fresh
evidence. It never launches a run, submits, or publishes. A person starts the runs with the commands it prints.

```
P=starter/.venv/bin/python
$P -m fora.pilot prepare SLUG ... --out DIR --history ../AgenticOR-five --set paired.compute_minutes=540
$P -m fora.pilot launch-command DIR          # control, combined, evaluate: run them in this order
$P -m fora.pilot report DIR [--earlier DIR]  # the verdict and a summary; --json for everything
```

`decide` prints the verdict alone, as JSON. The problems are arguments. The arms are data (`ARMS`: name, `fora.run`
flag, settings, folder layout, protocol paths that may differ).

## What prepare guarantees

- **One snapshot.** `DIR/control`, `DIR/combined` and `DIR/evaluator` each hold a copy of the code, `state/`,
  `algorithms/` and the problems' failure histories under `AgenticOR/`, beside their own `registry/`. Everything a run
  writes derives from that root, so an arm's own finalize publishes into its own registry only. Package manifest paths
  are redirected. The usage ledger starts empty. The literature cache is copied, not shared. Data and environments are
  plain links to the live folders: shared, and not write-protected.
- **Matched conditions.** Each arm's whole protocol (models, budgets, limits, seed blocks, code, registry key) is
  resolved and compared; a difference outside the mode's own settings refuses the pilot. `evaluate` checks that each
  arm froze exactly the prepared protocol. Seed blocks and rules match; the seeds A5 and A6 derive from a run's own
  folder and time do not.
- **A neutral suite.** Per problem, four ordinary and three adversarial cases from each family's A5 generator, on
  fresh seeds. Generators come from the newest earlier paired run, so they predate both arms, and both families
  contribute. A problem without them needs `--write-generators`: both families write one in the evaluator's folder
  (model calls). The suite is checked against both arms' exposure records before the start and again before use. The
  evaluator's `runs/` and `state/` have no permissions until `evaluate`. A process of the same user could restore
  them; nothing in an arm names the path.

## What evaluate does

1. Reads both closed runs through one adapter per layout (`read_paired`, `read_combined`). Missing or changed evidence
   leaves the suite sealed, and the problem can be evaluated again.
2. Measures the union of both shortlists once: exact bytes once, on the public cases, the union of both arms' required
   cases and the suite. A case either arm has seen is dropped for both.
3. Decides per arm with the unchanged rule (`selection.head_to_head`) by replaying those measurements. A
   `cross-reviewed` solver cannot displace an independently approved incumbent; it is still measured and reported.
4. Runs a dry C5 for each selected challenger with a fresh final suite bound to it, in a disposable copy of the arm's
   registry and against a token no registry has. `--approve` adds C5A (model calls). Kept controls are reported as
   kept.
5. Retires the suite, whatever happened. An interrupted problem has no result and is never measured again.

## Decision

`decide` is pure. Its verdicts:

| Verdict | When |
| --- | --- |
| `stop` | The combined arm loses an eligible problem, fails a required check, exceeds the budget, or shows no benefit |
| `inconclusive` | Evidence is missing, the control broke a rule, or something unresolved could change the answer |
| `repeat` | More problems end eligible, or cost or time falls with no quality loss beyond measured noise |
| `advance` | Every pilot passes with the same benefit, unchanged code and evaluation cases never used before |

Eligible, fallback, none and unresolved are counted apart. "Eligible" needs a kept control, or a challenger that
passed C5 and C5A; an approval that was not run is unresolved. The budget is per problem: both tracks' calls together
against the combined pool. Cost is tokens from the call records, never the number of calls. Models have different
prices, so without `--prices FILE` (`{"model": [input, output]}`) cost falls only when no model's input or output
tokens rise.

## Limits

- `final/combined.json` is assumed to have the paired record's keys, plus `authors` and `review_status` per shortlist
  row and `budget.calls_used`, `budget.tracks_unused_s`; candidates under `solutions/`, and the paired launch files.
- The combined mode's own C5A (lineage coverage, a critique by both families) is not called. A solver by both families
  gets the deterministic C5 and "C5A not run", so it cannot count as eligible until that step is connected.
- Elapsed time runs from the declared budget to the arm's final record. Run nothing else on the host meanwhile.
- The A5 kits' tiny cases are not in the union: they belong to one arm's own verification.
