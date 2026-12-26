# The matched pilot

`fora/pilot.py` compares the paired runner (control) with the combined mode on the same problems, budget and fresh
evidence. Preparation prints launch commands. Running those commands affects isolated copies only.

**The [fresh confirmation](GENERATOR-QUALITY.md) passed with 31/43 correct.** Before preparing a new pilot,
set `FORA_REGISTRY` to a [protected copy](PROTECTION.md) before `prepare`. The history argument alone does
not activate the eight champions. The command does not enforce the research threshold.

**Pin the validated generators.** The 32 scripts in the historical runs differ from the confirmation
scripts. With the local confirmation evidence available, export a trusted pack outside the worktree
history. Export checks the scoring result and copies only the scripts and their draw parameters.
Each script is executable code. Only use packs from a trusted source. The pack layout is
`<slug>/<track>/<kind>/{generator.py,knobs.json}`. An incomplete pack or a short draw fails preparation.
Preparation records the script hashes and parameters in the repeat conditions and generates new
cases. Without a pack the default still selects the newest historical generators for other experiments.

```
P=starter/.venv/bin/python
# Once, with a new directory for the champion copy
COPY="$PWD/../registry-pilot-champions"
PACK="$PWD/../pilot-generators"
$P -m benchmarks.quality_confirmation export --out "$PACK"
$P -m fora.champions "$COPY"
FORA_REGISTRY="$COPY" $P -m fora.pilot prepare SLUG ... --out DIR --history ../AgenticOR-five --generator-pack "$PACK"
$P -m fora.pilot launch-command DIR          # prints: control, combined, evaluate; run them in this order
$P -m fora.pilot report DIR [--earlier DIR]  # the verdict and a summary; --json for everything
```

`decide` prints the verdict alone, as JSON. `prepare` uses the launch profile of `fora.preflight` (`--minutes`, 540 by
default; every advanced strategy on) and then `--set`, for both arms alike.

### 27 December local experiment

The control launched on Wang, Hoffman, Nagy and StockSim. Two frozen draws each contain 48
verified cases, disjoint from one another and from the scoring confirmation. Each arm starts from
the same protected records. The second matched comparison deliberately keeps those records
fixed. A separate combined run reads summaries from the two completed combined arms to test
continuity. Only an `advance` verdict from the two matched comparisons permits expansion to eight.

The local experiment runs one problem at a time with one case worker per track and 540 minutes
per problem per arm. The shared Docker memory limit is 3,300 MiB with swap disabled. Some
problems omit the optional five-variant comparison under this budget. Both arms use the 3.14
solver image with `run.docker=false` inside it. Before any real release, separately replay the
package with the official solver and checker images. No pilot verdict authorizes submission.

**Cost.** Per problem and arm, up to 540 minutes, its own final step included, and up to 292 model calls before that
step (the default ceilings): up to 18 hours a problem for both arms, at one problem at a time. On top come one
evaluation of both shortlists and, with `--approve` (which the printed command contains), at most one C5A per arm: one
reviewing model, or both for a solver both wrote.

## What prepare guarantees

- **One snapshot.** `DIR/control`, `DIR/combined` and `DIR/evaluator` each hold a copy of the code, `state/`,
  `algorithms/` and the problems' failure histories under `AgenticOR/`, beside their own `registry/`. Everything a run
  writes derives from that root, so an arm's own finalize publishes into its own registry only. Package manifest paths
  are redirected. The usage ledger starts empty. The snapshot omits `scoring-*` and `portal.json` from `state/`
  to keep offline scoring data outside both arms. Data and environments are links to shared live folders.
- **Matched conditions.** Both arms run this code; the control is the paired runner with the mode off. So the pilot
  measures the switch on one revision. It is no comparison with an earlier one (`fcca949`): `--history` supplies
  records, never code. Each arm's whole protocol is resolved and compared. Only what the mode itself causes may differ:
  `combined.enabled`, the experiment id and the two author tracks it does not have. The total calls per role must be
  equal. `evaluate` checks that each arm froze exactly the prepared protocol. The printed commands run the same number
  of problems at once in both arms.
- **A neutral suite.** Per problem, ordinary and adversarial cases from each family's A5 generator, on fresh seeds.
  Generators come from an earlier paired run, so they predate both arms. Without a published checker, that run's two
  verifiers must agree on each witness. A problem without them needs `--write-generators`: both families write theirs
  in the evaluator's folder (model calls). The suite is checked against both arms' exposure records before the start and
  again before use. The evaluator's `runs/` and `state/` have no permissions until `evaluate`; a process of the same
  user could restore them, but nothing in an arm names the path.

## What evaluate does

1. Reads both closed runs (`read_run`): `final/paired.json`, the launch files, and the track folders or the team and
   verifier folders. Every nominee is checked again with the functions of `fora.paired.finalize`. Missing or changed
   evidence leaves the suite sealed, and the problem can be evaluated again.
2. Measures the union of both shortlists once: exact bytes once, on the public cases, the union of both arms' required
   cases (their kits', the team's list, both registries') and the suite. A case either arm has seen is dropped for both.
3. **One judge for both arms.** The published checker, when there is one. Otherwise all four verifiers, two per arm:
   every one must accept an answer with the same objective, or every one must reject it. No arm's verifiers can settle
   an answer alone or outvote the other's. If a verifier is missing or defective, or the four disagree on any answer
   after the retries, neither arm gets a decision on that problem.
4. Decides per arm with the same rule (`selection.head_to_head`) by replaying those measurements. The neutral
   evaluator applies the configured combined extreme-case policy to both shortlists. With the default setting,
   extreme cases are advisory, including disclosed adversarial regressions. A combined
   nominee whose review status may not displace the incumbent is measured and reported, and never wins.
5. Puts each selected challenger through its own arm's release step (`paired._c5`, or `_republish` for a historical
   version): C5 with a fresh final suite and the arm's own verifiers, then C5A. A solver of one author family is
   approved by the opposite model, one of both by both models (`changes.approve_mixed`). This happens in a disposable
   copy of the arm's registry, against a token no registry has. Bytes may be recorded in that copy; nothing is
   published, designated or submitted there, and the arms' and live registries are not touched.
6. Retires the suite, whatever happened. An interrupted problem has no result and is never measured again.

## Decision

`decide` is pure. Its verdicts:

| Verdict | When |
| --- | --- |
| `stop` | The combined arm loses an eligible problem, fails a required check, exceeds the budget, or shows no benefit |
| `inconclusive` | Evidence is missing, the control broke a rule, or something unresolved could change the answer |
| `repeat` | More problems end eligible, or cost or time falls with no quality loss beyond measured noise |
| `advance` | Every pilot passes with the same benefit, the same conditions and scored cases never used before |

The budget covers the final step too. A saving must hold over all problems and also over those eligible in both arms.
The same conditions are the same code, problems, settings and models, the same number of problems at once on the same
kind of host, and for each problem the same registry records and failure histories at the start: prepare a repeat before
anything else runs on these problems. The shared `state/` (for example the lessons in memory) is not bound by them;
`matched.snapshot` in `pilot.json` records its digest. A3 calls that A4 left unused, and the A2 calls of a track's
guaranteed chain, are granted by the coordinator and exceed no budget; so is the time
that C5 and the final step's own chain get from their start.

The report counts eligible, fallback, none and unresolved problems apart, and gives quality, time, tokens and review
status. "Eligible" needs a kept control, or a challenger that passed C5 and C5A; an approval that was not run is
unresolved. A `cross-reviewed` solver counts as eligible and is named so. Cost is tokens from the call records, never
the number of calls; a missing record leaves it unknown. Models have different prices, so without `--prices FILE`
(`{"model": [input, output]}`) cost falls only when no model's input or output tokens rise.

## Limits

- Requiring four verifiers makes a problem without a checker easier to hold than in either arm's own final step.
- Elapsed time runs from the declared budget to the arm's final record, without a combined problem's wait between the
  waves. Run nothing else on the host meanwhile.
- The A5 kits' tiny cases are not in the union: they belong to one arm's own verification.
- An arm's suspension of the shared incumbent removes it as that arm's control only.
