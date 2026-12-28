# How a repeat run improves a solver

Each new `--combined` run starts with two separate things. The authors receive a summary of previous
experiments on the same problem. The coordinator keeps the current eligible solver as the control for
the final comparison. By default the team improves an eligible, editable parent when available.
The [search and scoring guide](SEARCH-AND-SCORING.md) covers the time reserved for improving
that code, how A3 recovers a failed draft, and how to audit a completed comparison.

## What happens during a run

| Step | What changes on a repeat run |
| --- | --- |
| Launch | Match the problem, specification, checker and execution environment. Freeze earlier findings in `pin.json`. Every phase and resume uses that snapshot. |
| A0 | Freeze the incumbent, prior methods, component clues, failure classes and untried ideas in the research plan. Older records without a compatible key give hypotheses only. |
| Research | A new combined run refreshes the paper and GitHub reviews. A1 searches EJOR explicitly. The dossier links proposals to references, a component, an owner and a comparison. A resume keeps the existing review. |
| A1 | Both proposals and their reconciliation see the same findings. Identify a mechanism to preserve, a failed assumption to change, and an untested idea with an experiment that can disprove it. C0 still decides which plans are approved. |
| A2 | Prefer an approved plan over repeating a failed method with no positive evidence. A failed method remains available. Recover feasibility from the constraints using the current run's drafts. |
| A3 and A4 | Improve the same accepted solver. Compare operator changes and mathematical improvements against the parent. Prior gains are hypotheses to test again. |
| Alternative method | Prefer a different family, then a previously unbuilt family. Even after productive search, one approved alternative can use the remaining alternative budget. Search, review and comparison limits still apply. |
| A5 and A6 | The verification and adversarial prompts stay independent of the prior-work summary. Required regression tests, fresh suites and release review remain in force. |
| Final comparison | Compare against the eligible incumbent, then record what happened even if the incumbent stays. A new run can use these findings. |

## When the release changes

A challenger must pass the existing correctness, resource and review checks. The gains in ordinary validation
(V) and the weighted ordinary plus adversarial score (Q) must **each** exceed the larger of their measured
noise and the configured minimum gain. Under the default [combined protections](PROTECTION.md),
an ordinary case blocks promotion when its score loss exceeds both the configured allowance
(0.01 by default) and the spread of either solver's repeated scores on that case. Adversarial
validation still contributes to Q and the matched mean without a per-case veto. The matched pilot
applies the same rule to both arms. A tie, missing evidence or an inconclusive gain keeps a valid
incumbent in place.

Only a confirmed public-case failure can suspend a protected champion. Setup prepares the
[protected default](PROTECTION.md) for all eight problems. If no eligible solver exists, qualification and
fallback rules apply. A fallback is provisional. These safeguards apply to the scores measured in the
matched comparison. New cases, runtime variation and the hidden challenge distribution can change results.

## What the authors learn

- **What worked** includes verified baselines, shortlist nominations, development gains and actual releases.
  These are separate events. Only a winning solver matched by its recorded digest receives release credit.
- **What failed** includes failure classes across distinct drafts within each track, recurring terms shared by
  checker messages and the problem statement, revision requests, blocked variants and retained controls.
  An unmeasured attempt stays inconclusive.
- **What remains open** includes plans without a recorded build, their proposed moves and enabled strategy
  families without a tagged build. A missing family label is a gap in the record. Older methods may already
  use an idea under a different name. A proposed move alone provides no evidence of implementation.

The authors get a bounded selection. Solver source, raw reviews, example identifiers, inputs, decision
vectors and sealed scores stay out of the summary. Existing accepted versions, suspended versions and
fallbacks have distinct labels. Historical observations confer no eligibility or review approval.

## Example from Wang

With the full strategy profile, the next `wang2019_lmts` run can use experiments from
`20261222-101855` and `20261224-205129`. Several drafts failed around passenger service at the final
departure. The temporal departure-block destroy-and-repair plan reached method selection without a recorded
build. Earlier teams did try other combinations of large-neighborhood search and exact repair.

A useful next experiment would reserve enough remaining fleet time to serve outstanding demand before
committing a departure. Compare this rule with the same construction without the reservation. Vary
demand concentration, fleet slack and route overlap independently. Measure feasibility, objective quality
and runtime on fresh cases. This is a proposed experiment, with no performance claim.

## Inspect or reproduce a run

The offline checks below make no model calls. The JSON report shows the included run IDs and remaining
enabled families. The full profile and ordinary combined CLI enable ALNS, relaxation and hybrid search.
Explicit strategy settings and the matched pilot retain their configured choices.

```sh
starter/.venv/bin/python -m fora.preflight --combined --json
starter/.venv/bin/python -m fora.preflight --combined --cold --json
```

| Mode | Settings for a new combined run |
| --- | --- |
| Automatic | `--mode auto` is the default. Known problems use improvement. New ones start in discovery. |
| Fresh code with previous findings | `--mode discovery` |
| Blind to prior experiments on this problem | `--mode discovery --set combined.continuity=false` |
| Reuse of eligible code or historical repair seeds | `--mode improvement` |

The blind setting controls what the authors learn. The control, required checks and record of the new
experiment remain available. Start a **new run ID** to incorporate more recent findings.

Read `runs/<slug>/<id>/team/experience.md` for the full brief, `experience.json` beside it for counts and
`final/paired.json` for the decision. The round report records `discovery.informed` and
`discovery.prior_runs` for fresh builds.

## Shared history

Run `starter/.venv/bin/python -m fora.history` to index the eight problems across sibling AgenticOR
worktrees, registry backups, isolated development arms and saved submissions. The command only reads
source artifacts. It writes the operator archive under `../research-memory/`. Use `--source` for an
additional worktree. Use `--out` and matching `FORA_HISTORY` for a different archive location.
Repeated imports update the same source records and reuse identical files within a problem by SHA-256.

Open `README.md` in that folder for the problem index. Each problem has an overview, research backlog,
trial records and a program index. Source records include unfinished work, repeated registry snapshots and
diagnostics. Their count measures coverage. It cannot be used as a count of independent experiments.
The SQLite index and solver copies are operator data. Authors receive a filtered summary. The pilot
freezes the same summary in both arms and keeps the evaluator sealed. Combined phases and standalone A3
update an initialized archive. Reimport after external work or an abrupt shutdown.

## Literature review

The new combined review searches Crossref by EJOR journal identifier and checks venue, DOI and topic.
It targets three articles. `team/literature/ejor.json` distinguishes fresh retrieval from a curated
reading lead available for each current problem domain. If retrieval fails or falls short the record
preserves that fact. A lead based on a title alone cannot support a proposed experiment.
The dossier includes paper and implementation references and proposed experiments. The review
does not certify that an idea works. Each proposal needs an independent development comparison.

## Standalone A3

First use the offline input check. It reads eligible parents, published checkers and previous
formulations, then separates TRAIN and confirmation inputs. No models or solvers run.

```sh
starter/.venv/bin/python -m fora.evolution --check
```

The history index locates earlier combined runs across checkouts. The loader rechecks the actual
problem, key and input paths. Missing files, suspended parents and incompatible runs cannot provide
an executable baseline. If the history index is missing, use the shared history command above.
To transfer just the development inputs to another machine with the same published problems and
protected registry, export a local bundle. Keep the bundle outside Git.

```sh
starter/.venv/bin/python -m fora.evolution --export-inputs state/portable
starter/.venv/bin/python -m fora.evolution --check --panels state/portable/panels.json
```

The bundle contains the formulation, TRAIN and confirmation files with hashes and relative paths.
A fresh draw can also be supplied as JSON keyed by problem slug, each value containing
`train` and `confirm` arrays of serialized cases. Their reference answers are stripped.
Keep final cases in a separate file. A standalone search reuses available literature.
A new combined workflow refreshes the literature review.

A search starts only on explicit invocation. For example, use
`starter/.venv/bin/python -m fora.evolution --session focused --minutes 120 --panels state/portable/panels.json`.
Problems run sequentially. Two lanes search concurrently, each with the specified budget.
Each slice measures its parent again. Both lanes can use a leader confirmed on the complete shared
panel. If every parent fails a case, qualification stops with that case named. No case is removed.

Qualification, search, confirmation and the final comparison use metered process trees. Each lane's
1,750 MiB threshold counts the controller, worker, solvers and checkers. At most two lanes run at
once. Sampling leaves headroom under 4 GB. Short spikes between samples and unrelated processes
remain outside this guarantee. A monitoring failure stops the work. Check
`state/evolution/<slug>/<session>/a3-session.json` before using `--resume`.
Resume verifies the problem, source hashes, panels, code, models and frozen research context.

## Final comparison and package review

After a new session completes, use a separate file of fresh A5 validation cases. Its keys are the
slugs to compare, and each value is an array of serialized validation or adversarial validation cases.
The session stores its measured leader and canonical development hashes. The final step refuses
modified leaders, reused development or public inputs, incomplete evidence and suspended programs.
Older sessions without this evidence require a new session for this step.

```sh
starter/.venv/bin/python -m fora.finalize --session focused --panels state/final.json --out state/review
```

The comparison uses the exact current incumbent. Both programs run against the same published and
final cases. Ordinary failures block the new solver. Extreme failures contribute to the mean.
A positive lower bound on the paired 90% bootstrap interval and a mean improvement above 0.0002
select a challenger for review. Inconclusive evidence keeps the incumbent and saves the challenger
alongside its evidence. Each session is bound to its first final panel. An unchanged comparison
can be restaged in a new output directory without another evaluation.

The output includes `algorithms/`, `manifest.txt`, `decision.json` and the comparison evidence.
The export is for operator review. It grants no release approval, makes no registry change and never uploads.
The [tester integration](../integrations/tester/README.md) checks a proposed package.
Keep the exact uploaded files beside each portal receipt. The history importer requires a matching
`submission-N-manifest.txt`, `submission-N/algorithms/` and `submission-N-result.json`.
It checks the receipt ID against the upload log when available.

## Combined history

Completed combined runs write one digest under `state/experience/<slug>/<key>/<run>.json`. Older compatible
combined and paired runs in the same checkout are discovered automatically. The current run, incomplete
comparisons, invalid protocols and different problem versions are excluded. If you move to another checkout,
the following command imports compatible summaries once. It skips existing entries and leaves the source
worktree and shared registry unchanged.

```sh
starter/.venv/bin/python -m fora.experience --from-worktree ../AgenticOR-five
```

In this workspace that import found 16 earlier problem runs. Together with the eight local runs, the
offline rehearsal found 24 across eight problems. All ten cold problem identities had empty histories.
The local index is ignored by Git. Keeping the source run directories or backing up the index preserves it.

Implementation and offline tests are in [experience.py](../fora/experience.py), [team.py](../fora/team.py),
[paired.py](../fora/paired.py) and [test_experience.py](../tests/test_experience.py).
