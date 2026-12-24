# Independent objective: ranking without a published checker

**Rule.** A solver's own `objective_value` never establishes its score. When a problem publishes no checker
(`Problem.checker` is None, as in Stage 2), A5's verifiers recompute feasibility and the objective from the decisions,
and only their value is ranked, used as a reference or used as a search fitness. This holds in every run mode. With a
published checker nothing changes.

Before this, two programs returning the same decision worth 1 scored `Q = 2` when one of them claimed 2 and `Q = 1`
when it did not.

## Verdicts (`fora/recompute.py`, `Judge`)

| The verifiers | Row | Effect |
|---|---|---|
| All accept and recompute the same value, and the claim matches it | `ok`, with the recomputed value | Ranked |
| All accept, but the claim differs | `infeasible` | The solver's failure |
| All reject | `infeasible`, with the listed violations | The solver's failure |
| They disagree, or one crashes, is defective or is missing | `checker_error` | Unmeasured: decisions hold; 0 in a search |

- **How many.** Two distinct verifiers where a step declares two kits (`Context.kit_runs`), one where a run has a
  single kit. `RunResult.verifier_count` records how many distinct verifiers agreed. Identical code counts once.
  Verifiers in different runs keep separate votes even when their folders have the same name.
- **Why a false claim is rejected** rather than corrected: the white paper says so and all eight checkers in
  `data/problems` do it. Their tolerances run from equality to 0.1 %. A5's existing 1e-6 relative tolerance is kept, so a
  solver that rounds its objective is told so during development.
- **Examination.** Before a verdict counts, each verifier runs on its own kit's enumerated tiny cases: the known optimum,
  the same decisions with a wrong reported objective, and malformed decisions. All three probes need explicit
  verdicts. A crash on bad input disqualifies the verifier. Combined runs can borrow the other kit's settled
  examples when one kit has none. Without any settled examples the combined run holds. Standalone runs retain
  their existing policy for a kit with no examples.
- **Diagnosis.** No model and no person: a silent verifier runs once more. In a disagreement, a verifier that fails the
  other kit's tiny case is named defective when its own kit's enumeration confirms that case's optimum. The finding is
  in the row's message. The row still holds, because two verifiers have not agreed.

## Where it applies

`Judge` is passed where a checker's path goes. `recompute.checker_for(problem, ctx)` returns the published path or the
judge. Outside a run, `recompute.latest(settings, problem, python)` uses the newest qualifying kits.
Combined mode needs a pair even before the first kit is written. Once a problem has a team or verifier folder,
that rule also applies to replay and rollback outside combined mode. An earlier paired run can qualify only
when both verifiers pass examination on their own settled examples.

The version 2 examination rule invalidates older verifier self-tests and cached independent verdicts. A combined
run needs fresh self-tests under the new rule before its verifiers can qualify.

- Engine rows: `engine.judge`. With neither checker nor judge an answer is `checker_error`.
- All coordinator, A2, A4, A5 and A6 evaluations, the paired and cross-track comparisons, rechecks and replays.
- A3 and A4 searches: the job names the kits' folders (`job["judge"]`) and the evaluator runs the verifiers as a separate
  process. No verifier code enters a job, a prompt or an artifact. The violations a verifier lists do reach the writer, as
  A5's review findings already did.
- C5 and the fallback's Docker replay: `docker_gate.recheck` judges the image's answers; unsettled ones hold.
- Fallback ranking and reused evidence: the evidence key contains the judge's version.
- Witness references: `instances._check_witness`.

## Limits

- A verifier named defective is not repaired automatically.
- Suites a track froze before search carry witnesses judged by that track's verifier alone. The rows measured on them in
  the final step need both.
- Two verifiers that share one misreading of the statement agree with each other.
- A6's first datasets are generated while A5 prepares its kit, so without a checker their witnesses stay unverified.
- Reports written before this change still hold claimed values.
- `registry.verify_witness` still verifies nothing without a published checker.
