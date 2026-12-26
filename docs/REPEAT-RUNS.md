# How a repeat run improves a solver

Each new `--combined` run starts with two separate things. The authors receive a summary of previous
experiments on the same problem. The coordinator keeps the current eligible solver as the control for
the final comparison. The authors still write fresh code by default.
The [search and scoring guide](SEARCH-AND-SCORING.md) covers the time reserved for improving
that code, how A3 recovers a failed draft, and how to audit a completed comparison.

## What happens during a run

| Step | What changes on a repeat run |
| --- | --- |
| Launch | Match the problem, specification, checker and execution environment. Freeze earlier findings in `pin.json`. Every phase and resume uses that snapshot. |
| Research | The implementation reviewer can use the names of untried families to guide a related algorithm search. The academic dossier keeps its own cache. |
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

Only a confirmed public-case failure can suspend a protected champion. These protections require a
registry prepared with `fora.champions`. If no eligible solver exists, qualification and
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
enabled families. The full preflight profile enables ALNS, relaxation and hybrid search. A plain
`fora.run --combined` leaves those optional strategies off.

```sh
starter/.venv/bin/python -m fora.preflight --combined --json
starter/.venv/bin/python -m fora.preflight --combined --cold --json
```

| Mode | Settings for a new combined run |
| --- | --- |
| Fresh code with previous findings | Default `combined.independent=true` and `combined.continuity=true` |
| Blind to prior experiments on this problem | Add `--set combined.continuity=false` with independent mode enabled |
| Deliberate reuse of eligible code or historical repair seeds | Add `--set combined.independent=false` |

The blind setting controls what the authors learn. The control, required checks and record of the new
experiment remain available. Start a **new run ID** to incorporate more recent findings.

Read `runs/<slug>/<id>/team/experience.md` for the full brief, `experience.json` beside it for counts and
`final/paired.json` for the decision. The round report records `discovery.informed` and
`discovery.prior_runs` for fresh builds.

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
