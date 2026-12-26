# Combined search and scoring

The combined experiment now uses a bounded construction phase, a private repair option for A3,
and an iterative search over complete algorithm blocks. The final step compares independently
reviewed candidates on fresh evidence. The two writers still work on one portfolio.

The [December 26–27 scoring audit](SCORING-AUDIT.md) covers 34 submitted solvers across eight problems.
The medium confirmation got 20 of 43 pairs right. The [fresh A5 confirmation](GENERATOR-QUALITY.md)
got 31 of 43 right, clearing the threshold of 28. The pilot has not launched.

## What the Wang comparison shows

The [FrontierOR scoring rules](https://frontieror-challenge.com/docs/main/scoring) average scores
on private instances. Our local comparisons use generated instances and different references.
A high local score alone cannot establish a private improvement.

The 24 December decision was a **fallback**. Its selected solver still had two blocking
failures. The following replay verified all 154 saved observations across 11 programs and
14 scored cases, then reproduced all 11 recorded Q values. The table shows the three versions
with supplied portal results, matched by full solver hash.

| Wang version | Solver hash prefix | Original Q | Matched mean | Reported portal score |
| --- | --- | ---: | ---: | ---: |
| 19 December | `b4987960` | 1.334901 | 0.924110 | 0.9018 |
| 20 December | `dee35111` | 1.254108 | 0.924006 | **0.9579** |
| 24 December | `b0aa8461` | 1.389793 | 0.998714 | 0.9020 |

On the scored cases the 24 December solver beat the 20 December version five times and tied
nine times. No weighting of those observations with nonnegative weights can make 20 December
strictly better. Both local metrics got **one of three** pairwise comparisons right on this
archive. This older replay counts every unequal portal pair. The later confirmation excludes
differences below 0.0004, so only two of the three Wang comparisons count there.

Run the read-only audit from the repository root.

```sh
starter/.venv/bin/python -m fora.portal_audit runs/wang2019_lmts/20261224-205129 --replay
```

The audit shows `best_observed_portal`, `ranking_disagreement`, comparable pairs, ties and
agreement per metric. It reads [the supplied results](../benchmarks/portal.json) separately
from the evaluator. Group results only when the portal evaluation set and rules match.
An entry needs the problem key, cohort, full SHA-256 of the submitted file and observed score.
New comparisons store their own matched means. Use `--replay` for archived single-pass
fallback decisions with complete saved evidence. Missing or inconsistent archive evidence
stops reconstruction. The command never releases, reinstates or edits a solver.

## How the team spends its time

1. A1 and A2 have up to 55% of the development window for the first baseline wave, including
   input preparation. Its deadline is derived from the launch clock. Unused time rolls forward.
   Final evaluation, review and fallback reserves remain separate.
2. If the team has no accepted baseline, A3 can use the same writer's current failed C1 or C2
   draft under the approved formulation. Choose the lowest failure fraction with broader coverage
   breaking ties. Run at most six repair proposals and at most 45% of remaining development time,
   capped at one hour. Leave time for two complete checks. If no suitable draft or time remains,
   ordinary construction can continue.
3. Recovery compares feasible fractions across development cases, including regression cases.
   Each proposal sees aggregate symptoms. Failure on the first case no longer hides progress
   elsewhere. A promising draft goes through full C1 and C2, independent review, required cases
   and the change ledger before anyone else can develop it.
4. From an approved parent, A3 proposes two structural designs and can combine measured
   approaches. It sees recent hypotheses, feasibility, quality, runtime share and failure
   categories. It can replace all editable blocks. The shell, checker and scoring code are fixed.
   Equivalent syntax after removing comments and formatting costs no extra solver evaluation.
5. For quality exploration use up to eight public and TRAIN inputs spread across file sizes.
   When time is tight, shorten trial limits equally and remeasure the parent at those limits.
   Full development checks use their original limits. Three distinct feasible children tying the
   seed with no better or worse feasible child trigger an early stop. The coordinator can request
   harder, disjoint TRAIN cases from A6 and restart if calls, time and a generator remain.
6. A4 keeps its separate mathematical work and proof checks. Its OpenEvolve population fits the
   available evaluations. After a stall the next phase can start from a different independently
   constructed and accepted method. The team compares the portfolio again on common inputs.

The per-role call limits, phase deadlines and approval requirements still apply. Many expensive
model calls or a missing C0 approval can still leave a run without a verified baseline.

### Timing check against the December logs

These are allocations under the new policy, computed from saved launch windows. Filtering each
history to entries before the new cutoff left a repair candidate in each problem. This was a
read-only replay of draft selection. It does not establish that any repair would succeed.

| Problem | Development minutes | First wave | Remaining | Failures on selected draft |
| --- | ---: | ---: | ---: | ---: |
| Wang | 386.1 | 212.4 | 173.8 | 2 of 15 |
| Hoffman | 381.4 | 209.8 | 171.6 | 4 of 24 |
| Cordeau | 390.9 | 215.0 | 175.9 | 2 of 15 |

## How final selection works

- One verifier is asked to preserve realistic correlations and ranges as size grows. The other
  varies plausible correlations, concentration and bottlenecks. Both generate ordinary and
  adversarial suites independently of solver outcomes. They use the existing case counts.
- The fixed-reference ordinary score V and weighted score Q still have to improve beyond noise
  and the gain threshold for replacement. With the default [combined protections](PROTECTION.md),
  an ordinary case blocks promotion if its loss exceeds both the allowed drop and the observed repeat
  spread. Adversarial validation contributes to Q and the matched mean without a per-case veto.
  Public, training, regression and stress cases receive no ranking weight.
- For ordering qualifying contenders, `matched_mean` averages repeats within each scored input,
  then averages inputs equally. The reference for each input is the strongest of the verified
  witness and the complete programs' successful measured objectives on that input. This separates
  solutions that both hit the cap against a weak witness. Failures score zero. Missing measurements
  cannot earn a matched mean. The comparison is specific to that set of programs and inputs.
- The fallback chain still prioritizes public feasibility, required failures and missing evidence.
  It can use the matched mean only when a quality comparison is allowed. A fallback remains
  provisional. Previous portal scores stay out of development, screening and selection.

## What to inspect on the next run

| Record | Evidence |
| --- | --- |
| `team/state.json` | Baseline deadline and reserve under `paired`, optional `recovery_search`, phase parents and restart decisions |
| `team/evolution/*/result.json` | Calls, distinct programs, completed checks, rejected edits, per-attempt metrics and stop reasons |
| `final/paired.json` | Eligibility, blockers, head-to-head metrics, release outcome or provisional designation |
| `final/state.json` | Decision scores and `report.local_signal` with the count of scored inputs that distinguished contenders |

For a prospective test, keep the same problem version and compute allowance. Compare completed
evaluations, tie rates, independent parents, time left after baseline, and full-review pass rates.
Record new portal observations on previously unseen submissions in the same cohort. Compare both
metrics on identical solver pairs and report ties separately. Avoid tuning the generators or weights
to recover the ordering of three already observed submissions.

The [combined configuration](../fora.toml) exposes `baseline_fraction`, `recovery_trials` and
`iterative_search`. Setting `combined.iterative_search=false` selects the original A3 search
and disables draft recovery. Set `combined.baseline_fraction=1` for an unsplit first wave.
