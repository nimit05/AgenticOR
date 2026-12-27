# FrontierOR combined implementation review

## Follow-up on `52ef371`

The numbered findings below describe `aea125d`. Version 2 changed the implementation. The original checkboxes
are a historical record. See [Combined runs](COMBINED.md) for the current behavior.

| Area | Fix in this follow-up | Regression coverage |
| --- | --- | --- |
| 03 · Closing evidence | Both finalization and the pilot hold before validation if the team's required-list digest is missing or changed, or too few verifiers qualify. | [Finalization](../tests/test_combined_run.py) and [pilot](../tests/test_pilot.py) |
| 04 · A5 | A crash on a false claim or malformed answer fails the self-test. A5 and audit calls must match the pinned models. The final step reads the tested kit and detects conflicting copies. | [Verifier sessions](../tests/test_team_evidence.py) |
| 04 · Replay | Two runs with matching folder names retain both votes. Combined replay skips a lone verifier and older paired kits without successful examinations. | [Independent objective](../tests/test_recompute.py) |
| 07 · C5 | A partial Docker report previously allowed release with the regression rows absent. Native and requested Docker reports now need every requested case exactly once, with the correct kind and limit. | [Release path](../tests/test_release_path.py) |
| 09 · Required cases | A5 verdicts carry the number of distinct verifiers in agreement. One verifier cannot clear a combined requirement. Ambiguous batch inputs receive no credit. | [Required cases](../tests/test_team_evidence.py) |

The stricter verifier checks invalidate older self-tests. Docker remains configurable. The offline tests use
simulated replay reports to exercise release decisions. A live image replay and a matched model pilot are separate
checks before rollout.

**Verification.** The full suite started during the review and finished with 1,521 passes and two skips. The
Hoffman designation had changed since the historical snapshot, and the official Docker replay was unavailable.
After the last code change, two targeted runs covered 451 tests with 450 passes and the Docker skip. These
runs overlap the full suite. Both combined preflights passed. The eight-problem dry package contained four
incumbents and four fallbacks. The cold preflight scheduled all ten problems.

## Original review of `aea125d`

**Recommendation — keep the combined coordinator and hold production rollout.** The team can extend the same solver across model families. The release path can still accept a component after a reviewer rejected it, omit known failures, or publish with incomplete evidence. Fix the release decisions first.

Reviewed `five-combined` at `aea125d` against `fcca949` and the [fully combined design](FrontierOR-Fully-Combined-Architecture.md). The diff covers 52 tracked files. Source line numbers refer to the reviewed revision. The [implementation notes](COMBINED.md) and [pilot](PILOT.md) describe the intended behavior of this checkout.

**Where to start.** Add three tests that fail on this revision. A C0 hold must prevent a new baseline, a C3 veto must prevent integration of that parent, and a damaged required list must prevent a historical winner from taking over. These cover the most consequential gaps between the individual checks and the final decision.

| Priority | Work | Completion criterion |
| --- | --- | --- |
| [P0](#p0--fix-before-publishing-any-combined-winner) | 01–08 · Release integrity | Every path to an eligible solver enforces the same evidence and review rules. |
| [P1](#p1--fix-before-relying-on-a-matched-pilot) | 09–17 · Coverage, restart, budgets and pilot | Passing candidates survive rechecks, a restart repeats no decision, and a matched pilot can support a rollout decision. |
| [P2](#p2--improve-search-diversity-and-reproducibility) | 18–20 · Search diversity, isolation and launch settings | The default workflow is reproducible and the team can exercise the intended methods within host limits. |

**Keep** the single development portfolio, two private A5 sessions, content-based required cases, append-only change history, and distinct `cross-reviewed` status. The [mixed-author test](../tests/test_team.py#L207) exercises GPT building, Opus evolving, then GPT continuing from that result. Keep the paired runner available as a control.

## P0 · Fix before publishing any combined winner

### 01 · Require positive C0 and C1 decisions from the correct reviewers

**Reproduced.** Three separate [TeamRun](../tests/test_team.py#L32) trials published `T/fresh`. In the first, every formulation review returned `HOLD`. In the second, every formulation review returned `REVISE`. In the third, every first-run review returned `HOLD`. The [inherited C0 loop](../fora/coordinator.py#L2185) carries open objections forward. [Team preparation](../fora/team.py#L563) stores the result as reviewed and [C1](../fora/coordinator.py#L2410) advances a hold to C2. A separate model-substitution test let GPT answer the selected Opus A1 call and review that formulation itself. [Review routing](../fora/team.py#L441) used the assigned side.

- [ ] Bind C0 to the exact formulation, producing calls, actual answering model and opposite reviewer. Verify pinned identities at proposal, reconciliation, revision and review. Retry or hold a substitution. Keep formulation authorship separate from program authorship.
- [ ] Require C0 PASS before building and C1 plus C2 PASS for a new baseline. Invalidate dependent decisions on revision. On restart, reload the evidence and recheck the binding. Keep unresolved drafts out of the eligible portfolio.
- **Regression test** — Run the three cases above, a silent writer substitution, a restart with a pending C0 and a successful retry. Only the last may progress once the missing approvals arrive.

### 02 · Stop rejected heuristic changes from entering an integrated solver

**Reproduced.** With one search phase, assign development scores B = 10, H = 14, C = 11 and HC = 13. Set `review_candidate` replies to `REVISE` then `PASS`. H failed C3. HC won and was published with ledger checkpoints `C2 → handoff → C4`. [Variant construction](../fora/coordinator.py#L4007) combines H and cuts before H clears C3. [Team.settle](../fora/team.py#L177) recursively accepts the parent on a generic change review. [Selection](../fora/coordinator.py#L4073) tests the gain over B and chooses just one checkpoint.

- [ ] Track the required substantive review for each parent and component. A handoff can verify the diff only after its required checkpoint passed. Keep a veto attached to those bytes until resolved. Apply the same rule to [price integration](../fora/team.py#L287).
- [ ] Require C4 for the mathematical claim and C3 for the changed program. Compare HC against eligible H and C controls under identical conditions. Preserve the HR checks against the component controls and pricing disabled.
- **Regression test** — Extend the [cuts integration test](../tests/test_team.py#L301) with the scores above. A rejected H must never become a parent. With H accepted, the weaker HC must lose to H. Add the equivalent rejection case for HR.

### 03 · Apply missing-evidence holds to the entire final decision

**Reproduced.** Seed `old` and then `inc`, score `old` at 12 against 10, close the team and corrupt its temporary `required.json`. The team reported a damaged list and held its nominee. The finalizer compared the control and historical solver anyway, then installed `old`. [The audit](../fora/paired.py#L2427) runs inside nominee admission. [Historical admission](../fora/paired.py#L2506) proceeds separately and [required-list assembly](../fora/paired.py#L2613) silently skips an unreadable team kit.

- [ ] Evaluate [team-wide holds](../fora/team_evidence.py#L166) once before opening suites or admitting any contender. Fail closed on missing required files, an invalid witness, insufficient sound verifiers or an unauthenticated audit. Preserve an eligible control. Record the cause without blaming a solver.
- [ ] Save the required digest and version in the closed shortlist and compare again before measurement and publication. Reconcile legitimate additions explicitly. A lost list and marker together must never become a new empty list.
- **Regression test** — Extend [the damaged-list test](../tests/test_team.py#L407) with an incumbent, an eligible historical leader and an awaiting archive. Assert zero suite opens, C5 calls, suspensions and registry changes. Repeat with no new nominees.

### 04 · Require demonstrated independent scoring without a checker

**Reproduced with the real engine.** Using [the toy knapsack harness](../tests/test_recompute.py#L72), two distinct verifier sources that echoed the claim and had no settled tiny examples gave `LIAR` an `ok` score of **8 for decisions worth 7**. [Examination](../fora/recompute.py#L111) succeeds on an empty set, and a crash on a negative probe can escape the checks. [The cache key](../fora/recompute.py#L65) includes names and objective values but omits the instance and expected solution bytes. In another test, [latest](../fora/recompute.py#L262) selected a newer partial run and reduced two required verifiers to one.

- [ ] For combined runs without a published checker, require two distinct audited, pinned verifiers with settled examples. Each must pass known decisions, malformed decisions and false-claim probes with explicit verdicts. Retry a missing verdict within budget, then hold.
- [ ] Bind the audit and self-test to the exact verifier, test inputs, expected solutions and protocol. Validate the copy actually used by [finalization](../fora/paired.py#L2396). For [replay and rollback](../fora/release.py#L545), use a recorded qualified pair and its required count. A partial newer folder cannot lower the count.
- **Regression test** — Cover empty examples, crashing negative probes, a changed solution under the same name and value, a missing second kit, and a correct pair that recomputes 7 and rejects 8.

### 05 · Keep every witnessed feasibility failure, even when training is sampled

**Reproduced at the sampling boundary.** With [the default keep count of four](../fora.toml#L261), [A6 sampling](../fora/agents/a6_adversary.py#L1213) kept only two of five failures on one axis. [The adversary](../fora/agents/a6_adversary.py#L1146) hands off only the sample as training cases. [The team](../fora/team_evidence.py#L905) discovers blockers from that sample. Three valid counterexamples can disappear from all subsequent checks.

- [ ] Return all measured feasibility failures with case, witness and solver hash before sampling. Verify and deduplicate by content, record each blocker, advance the required version and recheck all candidates and the control. Apply diversity and size limits only to training examples.
- [ ] Keep gaps as training evidence. Queue missing measurements for bounded retry or hold. [The completion record](../fora/team_evidence.py#L867) must distinguish an unresolved probe from a completed one.
- **Regression test** — Submit five unique same-axis witnessed failures, one duplicate, one quality gap and one checker outage. Require five distinct blockers, no false failure, and rechecks against the same five cases at comparison and C5.

### 06 · Enforce the same review policy inside registry writes

**Reproduced.** In the [temporary registry harness](../tests/test_changes.py#L610), the [shortlist policy](../fora/changes.py#L988) refused a `same-family` replacement for an independent incumbent. Direct publication installed it. A rollback with a successful mock recheck also installed an older solver whose status was missing. [Registry.displaced](../fora/registry.py#L643) checks just one status combination.

- [ ] Use a shared eligibility function at admission and under both the [publish](../fora/registry.py#L790) and [rollback](../fora/registry.py#L1488) locks. Check the authorizing evidence, current incumbent and strict independence policy. Preserve the strongest valid authorization for identical bytes. Document how historical records without a status can regain eligibility.
- **Regression test** — Exercise direct publication and rollback with independent, cross-reviewed, same-family, unverified and absent statuses. Assert every refusal leaves the incumbent, generation and authorization unchanged. Cover strict mode with and without an incumbent.

### 07 · Require full C5 replay and complete source at C5A

**Reproduced in the offline harness.** A combined release passed with Docker status `off`. [C5](../fora/coordinator.py#L5958) allows the check to be disabled or capped. Separately, a 77,510-character single-author historical program received independent approval with a middle marker missing from the review prompt. [Historical release](../fora/coordinator.py#L7433) discards even valid single-author coverage, so [approval](../fora/coordinator.py#L6139) uses the [60,000-character clip](../fora/agents/a5_checker.py#L2496).

- [ ] Require full native and image replay of the frozen bytes over public, required and final cases for production combined eligibility. Compare expected and returned case IDs, limits and outcomes. Keep Docker-disabled runs available as isolated diagnostics and exclude them from production eligibility and pilot advancement.
- [ ] Preserve valid single-author and mixed coverage through historical release. Apply the [whole-program review rule](../fora/changes.py#L1082) to every path, including older records. Hold if the exact program cannot be reviewed in full.
- **Regression test** — Try disabled Docker, an unavailable image, a cap that omits one required case and a replay missing one row. Test a source marker beyond the clipping boundary on first release and historical recheck. A valid decision must include that marker or hold.

### 08 · Make invalid change evidence fail package verification

**Reproduced.** After releasing a mixed solver in a temporary registry, I replaced both stored copies of `evidence/changes.json` with `{}`. The change reader reported an unreadable bundle. `check_entry` returned zero refusals, the builder counted one incumbent and verification returned `ok=True`. [Provenance collection](../fora/submission.py#L210) produces a warning and [verification](../fora/submission.py#L795) compares two equally broken summaries.

- [ ] For combined publications, require the authorizing change bundle and its digest wherever the approval depends on them. Validate the chain, final hash, protocol, reviewer coverage and authorization during staging, verification and rollback. Treat an invalid chain as a failure of incumbent eligibility. Keep explicitly designated fallback reporting separate.
- **Regression test** — Extend [the existing corruption test](../tests/test_changes.py#L567) through build and verify. Damage the evidence before staging and again after a clean build. Include a third-reviewer upgrade and an older valid paired release.

## P1 · Fix before relying on a matched pilot

### 09 · Count valid two-verifier passes on required cases

**Reproduced with the real engine.** A witnessed toy case scored 7 and returned `ok`, `measured=True`, `checked=False` with two agreeing verifiers. [Required.passed](../fora/team_evidence.py#L587) discarded it and left the case missing. [The engine](../fora/engine.py#L634) uses `checked` specifically for a published checker. [Team.verified](../fora/team.py#L160) consequently holds a sound solver as soon as a required case exists.

- [ ] Record the judgment source, required count and verifier digest on results. Accept published checks or complete qualified consensus under the current protocol. Preserve the distinction from unchecked answers and invalidate cached passes when the judging evidence changes.
- **Regression test** — Add a positive counterpart to [the disagreement test](../tests/test_team_evidence.py#L231). Check `complete=True`, no missing cases, and a baseline eligible for search. Remove one verifier and require a hold.

### 10 · Use the evaluated solver hash for baseline eligibility

**Reproduced.** Seed `inc` with either `legacy-1` or `legacy-2`, adopt it and add one unrelated witnessed regression. After `defend()`, the measured hash passed every case, yet `baseline_stands()` returned false and `strongest()` returned no solver. The current loader passed the same test. [Adoption](../fora/team.py#L658) recomposes the solver, [recheck](../fora/team_evidence.py#L714) keys results by executed bytes, and [baseline_stands](../fora/team.py#L850) asks for the original root hash.

- [ ] Use [exact_sha](../fora/coordinator.py#L469) consistently for measured eligibility, failures and search parents. Retain the old hash as the immutable control and record the loader transition separately in the ledger.
- **Regression test** — Run all three loaders with passing and failing regressions. Verify that only the bytes actually measured inherit each result and that a passing recomposed parent remains usable after restart.

### 11 · Filter candidates by attainable approval before spending shortlist slots

**Reproduced.** With `release.independent_review=require`, no incumbent and no third reviewer, a higher-scoring mixed solver won the comparison, failed C5A and left an eligible single-family baseline unused. [set_apart](../fora/paired.py#L2034) skips filtering without an incumbent. [Team.close_track](../fora/team.py#L1085) caps the portfolio before filtering. [Historical and archived rows](../fora/paired.py#L2483) join afterward and can even reintroduce a hash set aside for diagnostics.

- [ ] Compute attainable status for new, historical, deferred and archived candidates before the cap. Apply strict mode even on a first release. Deduplicate competing and diagnostic hashes together. Use the same rule in [pilot selection](../fora/pilot.py#L678).
- [ ] When an independent control is protected, preserve at least one viable search path within budget. If every improvement is diagnostic, try an eligible alternative. A high-scoring ineligible candidate must never consume the only C5 attempt. Preserve the single comparison and no reranking after C5.
- **Regression test** — Cover the cold strict run, a one-slot shortlist, a higher-scoring mixed historical candidate and an independently approved incumbent. Repeat with a qualified third reviewer and verify that the eligible set changes.

### 12 · Make finalization run once per problem and run ID

**Reproduced.** Calling `TeamRun.finalize()` again after a completed release drew four new suites and selected a winner again. [Resume](../fora/paired.py#L3483) skips closed development, then [still invokes finalization](../fora/paired.py#L3530). [Finalization](../fora/paired.py#L2327) renames the original result and [redraws](../fora/paired.py#L2582) after the original suites have retired.

- [ ] Persist a locked decision record bound to run, protocol, shortlist, required digest, suite IDs, measured hashes and publication token. Return a verified terminal result on resume. After interruption, resume only an unfinished step for the same winner, or hold if the prior evidence cannot be recovered.
- **Regression test** — Resume after opening a suite, after selection, after a veto and after registry publication. Assert one comparison, no second draw, no second winner and at most one publication. Race two finalizers on the same run.

### 13 · Use the fallback reserve when a closed run produces no usable solver

**Reproduced.** With an empty registry and malformed A2 builds, a normally closed team produced no solver, no construction attempts and no fallback. [Team.ensure_solver](../fora/team.py#L687) delegates rescue to the final step. [Normal finalization](../fora/paired.py#L3095) only calls [chain](../fora/coordinator.py#L782), which ranks existing candidates. [Interrupted runs](../fora/paired.py#L2094) have a separate construction path.

- [ ] Use one bounded rescue path for closed, interrupted and budget-held runs with an authenticated launch. When the pool is empty or every candidate fails public cases, use the reserved A2 calls for construction and repair. Rank all available bytes on common evidence. Produce a flagged fallback or an explicit reason no runnable bytes could be recovered.
- [ ] Reserve fallback time once. [The launch plan](../fora/paired.py#L1503) already excludes it from development. [The inherited deadline](../fora/coordinator.py#L1472) can subtract a further 1,800 seconds on the 30-minute cold-start profile.
- **Regression test** — Cover no candidates, all public failures, first successful repair, exhausted rescue, and an existing eligible control. Assert a single reserve, no unauthorized promotion and no rescue work after the round deadline.

### 14 · Recover every call charge and pending review across restarts

**Reproduced for accounting.** A recorded answered A3 call with a stale state snapshot left the full one-call A3 allocation available after resume. [Cast.resume](../fora/tasks.py#L492) reconciles A2 only. [Context creation](../fora/coordinator.py#L7634) restores the other roles from state. Separately, [pending C3 and C4 arguments](../fora/team.py#L468) exist only in memory. After restart [reviewers_back](../fora/team.py#L503) can withdraw the pending item.

- [ ] Persist reservations, actual answers, bounded refunds and transfers per call ID before dispatch and reconcile every role, including verifier sessions and search workers. A request in doubt must never be silently granted twice.
- [ ] Persist enough information to recreate each review from its subject, phase, parent hashes, evidence and required version. On recovery, prioritize ready reviews and revalidate the actual parents and version at commit. [close_review](../fora/team.py#L436) currently passes back the task's original values. Set explicit task deadlines at [creation](../fora/team.py#L315).
- **Regression test** — Interrupt between each answer and state save, during a refund, and with pending C3 and C4 reviews. Resume twice. Assert stable charges, exactly one disposition per draft, and a new review when the evidence changes.

### 15 · Enforce one absolute round deadline

**Code path.** [The CLI](../fora/run.py#L671) ignores `--round-minutes` whenever a run ID is supplied, including a new ID. [The watchdog](../fora/paired.py#L3506) grants at least ten minutes to finalization. [C5](../fora/paired.py#L3286), [interrupted fallback](../fora/paired.py#L2095), [held-budget rescue](../fora/paired.py#L2149) and [rescue_phase](../fora/coordinator.py#L7515) can grant new time after the recorded cutoff.

- [ ] Set the deadline on first launch even with a caller-selected ID. On resume reuse the authenticated absolute end. Clamp every solver, verifier, model call, replay, rescue and publication to that end. Allow metadata-only finalization and process cleanup afterward.
- **Regression test** — Use a fake clock with an expired round, a near-deadline C5, a new named run and a resumed run. Preserve [round reporting](../tests/test_round.py#L270) while asserting zero new computation or publication after expiry.

### 16 · Reject pilot overruns and reconcile call transfers

**Reproduced.** [budget_check](../fora/pilot.py#L590) returned `respected=True` for a 540-minute run with 100 seconds of development time left and `unused_s=-900`. It checked the development boundary and missed a 15-minute final overrun. [The final account](../fora/paired.py#L3345) contains both values. Conversely, [the search](../fora/coordinator.py#L5126) can transfer A4 capacity to A3 while the pilot checks the original per-role limits.

- [ ] Verify total elapsed time, pauses, final approval, retries, rescue and the complete reconciled call ledger. Require the same transfer rule and overall ceiling in both arms. Record missing evidence as unknown. Distinguish actual arm spend from neutral evaluation and dry-release overhead.
- **Regression test** — Reject the overrun above, hold missing elapsed-time records, and distinguish an authorized transfer from overspending. Verify that a missing worker log cannot count as a saving.

### 17 · Require repeatable, comparable pilot results

**Reproduced using the pure decision functions.** [decide](../fora/pilot.py#L1047) returned `advance` for successive coverage gains on disjoint problem sets. [judge](../fora/pilot.py#L1017) credited a cost benefit when the only saving came from an unresolved problem and the eligible problem was unchanged. [Evaluation](../fora/pilot.py#L830) also records the original frozen cases as the repeat evidence, including cases removed from scoring.

- [ ] Bind every repeat to the same declared problems, cold-start conditions, starting snapshot, code, resource policy and model pair. Require distinct pilot identities and fresh cases actually scored. Recheck ordinary and adversarial coverage after removing overlaps and record both pre- and post-filter counts.
- [ ] Evaluate unresolved cases before crediting savings. Require matched eligible outcomes and measured quality for cost or time claims. Report changes in coverage separately. Keep a control failure inconclusive and a combined policy violation a stop.
- [ ] Label the control accurately. [Preparation](../fora/pilot.py#L368) copies the current source into both arms. `--history` supplies state and records. This measures the combined switch on one revision. To claim a comparison against `fcca949`, run that pinned revision separately under a documented compatibility protocol and record both code digests.
- **Regression test** — Two disjoint problem sets, changed settings, identical suite contents under new names, an unresolved-only saving and a missing judge must all prevent advancement. Two complete equivalent repeats with fresh evidence and the same measured benefit may advance.

## P2 · Improve search diversity and reproducibility

### 18 · Spend the alternative budget on a different method

**Reproduced.** After adopting an incumbent with method `m1`, the next fresh build also chose `m1`. [Adoption](../fora/team.py#L647) omits the method from the tried list. [The alternative selector](../fora/team.py#L986) relies on [names alone](../fora/agents/a1_formulation.py#L509).

- [ ] Record the adopted or repaired strategy. Compare alternatives using the strategy family, construction, neighborhood or decomposition and recovery plan. Keep a clean source-free session. Record why an alternative is genuinely different or why it was skipped.
- **Regression test** — Adopt `m1`, provide a renamed copy and a distinct `m2`, then stall. Require `m2` or an explicit skip if no distinct plan fits. Check that no incumbent source reaches the writer.

### 19 · Isolate A1 proposal files and register A6 exposure before use

**Code paths.** [The concurrent A1 calls](../fora/team.py#L585) use contexts sharing one folder. [Both write](../fora/agents/a1_formulation.py#L450) the same literature and formulation paths before the team saves per-side copies. A1 can also persist unreviewed mathematics to shared memory. [A6 runs the candidate](../fora/agents/a6_adversary.py#L1112) before [the team registers the inputs](../fora/team_evidence.py#L894). A worker failure between those operations can leave the exposure history incomplete.

- [ ] Give each proposal a separate scratch folder and a read-only dossier snapshot. Publish the reconciled, approved result once. Either collect both families' literature contributions or record the single-writer exception to the design.
- [ ] Persist each adversarial batch and its actual generator version before measuring it or sharing feedback. On interruption recover the pending rows, or hold affected comparisons if exposure cannot be established.
- **Regression test** — Force interleaved A1 writes and a restart between A6 rounds. Both original proposals must remain recoverable. An input already used during development must be excluded from every sealed suite.

### 20 · Make launch settings explicit and test the complete strategy path

**Configuration gap.** [The plain combined flag](../fora/run.py#L667) enables team routing. [ALNS, relaxation and hybrid search](../fora.toml#L126) default to off. [The rehearsal profile](../fora/preflight.py#L43) enables all three and uses two concurrent problems by default. [The normal launcher](../fora/run.py#L699) inherits four. [The host-load estimate](../fora/round.py#L288) describes per-problem fan-out, while the launcher limits concurrent problems.

- [ ] Define one documented full-strategy launch profile and use it consistently in preflight, pilot and actual launches. Print and freeze the effective switches, role limits, deadlines and worker counts. Keep explicit opt-outs and the paired control reproducible.
- [ ] Bound aggregate worker and memory use across active problems. Keep the existing per-process limits. Validate the limit under concurrent search, verifier and finalization workloads.
- **Regression test** — Drive a combined toy problem through ranked A1 strategies, A2 construction, A3 ALNS, A4 relaxation, A2 price integration, matched ablations with pricing off, A5 and A6, then a single C5/C5A decision. Deliberately fail pricing and confirm the unpriced feasible path survives. Verify that actual and rehearsed settings agree.

## Verification and test maintenance

The release reproductions used isolated toy registries, scripted models and simulated solver outcomes unless explicitly identified as real-engine checks. The offline preflights exercised planning and disposable packaging. No live model contest, submission, production registry change or real Docker replay was performed. These checks establish implementation behavior. Competition quality and cost remain unmeasured.

| Check | Result |
| --- | --- |
| Focused rerun of nine combined, review, scheduler and pilot modules | All 259 passed. The failure scenarios described above were separate probes outside the existing suite. |
| Full offline discovery on `aea125d` | 1,414 tests. 1,407 passed, 5 failed and 2 skipped. The initial sandboxed run blocked in the watchdog test. The completed run allowed process inspection. |
| Five failing tests rerun on `fcca949` | All five failed at the same assertions. They predate this branch in the current workspace. |
| Combined preflight | Eight practice problems. A disposable package verified with four incumbents and four flagged fallbacks. |
| Combined cold preflight | Ten synthetic problem entries scheduled without a published checker. This exercises launch planning only. |
| Skipped tests | [Hoffman’s designation changed](../tests/test_failure_counts.py#L585) and [the official Docker replay was unavailable](../tests/test_infra_docker.py#L79). |

**Separate test maintenance.** Keep historical expectations in versioned fixtures. Use a separate read-only check for the current registry and report any incompatible records for investigation. Avoid rewriting operational history to make tests pass.

| Existing failing assertion | Change needed |
| --- | --- |
| [December package](../tests/test_dry_build.py#L239) | Test the old manifest against a frozen copy of its matching package. Test unexpected extra files separately. |
| [Legacy hashes](../tests/test_loader_compact.py#L351) | Pin the ten expected records. Investigate the extra double-wrapped record independently and keep the rejection test. |
| [StockSim recomposition](../tests/test_loader_compact.py#L413) | Exercise an unmigrated fixture and a second run where the recomposition is already recorded. |
| [Archived designations](../tests/test_paired_archived.py#L337) | Pin the original designation and run evidence for backfill. Add a moved-designation case. |
| [Repair seed permissions](../tests/test_repair_line.py#L574) | Split missing-authorship and already-recovered fixtures. Retain the cross-family permission checks. |

### How to rerun the checks

Run from the `AgenticOR-five-coord` root with the project environments available. The watchdog test needs permission to inspect its child processes.

```bash
starter/.venv/bin/python -B -m unittest discover -s tests -t . -p 'test_*.py'
starter/.venv/bin/python -B -m unittest tests.test_changes tests.test_combined tests.test_combined_run tests.test_team tests.test_team_evidence tests.test_recompute tests.test_pilot tests.test_tasks tests.test_round
starter/.venv/bin/python -B -m fora.preflight --combined
starter/.venv/bin/python -B -m fora.preflight --combined --cold
```

### Recommended merge order

1. Add the negative tests for 01–08. Make every eligibility decision verify the same prerequisites, including historical releases, rollback and staging.
2. Fix 09–17 and replay both cold and seeded runs under interruption. Include the legacy loaders, strict approval mode and late A6 failures.
3. Complete 18–20 and the historical fixture work. Bump the [combined protocol version](../fora/combined.py#L23) for changed semantics and retain the old run records.
4. Run the matched pilot on Hoffman, Wang, Barnhart and a clean start in isolated registries. Repeat on fresh evaluation inputs with the same problem set. Require every release and isolation check to pass. Advance only with a repeatable coverage gain or equal coverage and comparable quality at lower measured cost.
