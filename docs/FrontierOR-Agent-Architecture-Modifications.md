# FrontierOR architecture changes · Solver selection and overfitting

**Proposed amendment · 20 December 2026 · Reviewed against `five-agent-architecture` at `baa459a`**

**Keep the strongest eligible solver for each problem, give both model teams a chance to improve it, and require evidence from unseen cases before replacing it.** A solver that later fails a confirmed feasibility check stays in the archive and loses submission eligibility.

This proposal amends sections 2, 4, 6, 7 and 8 of the [six-agent design](FrontierOR-Agent-Architecture.md). It retains A1–A6, the two parallel author and reviewer pairings, and the C0–C5 checkpoints. The changes below take precedence where the original design describes a single starting solver, scoring, final testing or fallback. They are proposed changes to the [current implementation](../AgenticOR-five/docs/ARCHITECTURE.md).

## 1. What the last submission tells us

The [20 December submission](../AgenticOR-five/submissions/20261220-baseline/submit.log#L38) scored **1.00629** and passed **17 of 17 private instances**. All eight [packaged solvers](../AgenticOR-five/submissions/20261220-baseline/MANIFEST.txt) matched their generated releases. Six came from A2. A3 improved Bodur and Fischetti. The [rerun of the merged architecture](../AgenticOR-five/runs/rerun.log#L1) started after this submission completed.

| Observation | Design consequence |
|---|---|
| Hoffman rose from 0.2463 in the previous best submission to 1.0000. It accounted for about 94% of the overall gain. | Report changes per problem and the number of feasibility failures alongside the overall score. |
| StockSim fell from a previous best of 1.0076 to 0.9595. Barnhart fell from 0.9884 to 0.9857. Two other [StockSim candidates](../AgenticOR-five-select/state/releases/stocksim2026/ledger.json) won local comparisons with Docker disabled. | Bring eligible historical versions and experimental challengers into a common evaluation. A local win alone cannot establish the best solver. |
| Each submitted run had one synthetic validation case. C5 reused all 16 C2 stress cases. The same solver hashes passed only two of five [deliberately difficult external checks](../AgenticOR-five/runs/branch-comparison-9rbrrtg0/review.md). | Separate development, ranking and final verification. These checks expose coverage gaps. They do not establish a general failure rate or prove memorization. |
| Separate [repair experiments](../AgenticOR-five-repair/runs/summary-20261220-154813.json) still reported Hoffman and Wang as released with four and three unresolved blocking failures respectively. | Track submission eligibility separately from release history. These experiments used different solver versions from the submission. |

Use portal scores for retrospective reporting only. Keep them out of prompts, fitness functions, candidate ranking and threshold tuning. The [official score](https://frontieror-challenge.com/docs/main/scoring) uses private cases and rewards the best completed submission for the round. Combining past per-problem maxima gives only a hypothetical score.

## 2. Improve two starting solvers in each model track

The **incumbent** is the current eligible solver for a particular problem specification and execution environment. At the start of a run, the coordinator pins its exact bytes and SHA-256. The original stays unchanged throughout the experiment.

| Parallel track | Authors for A1–A4 and A6 | Independent A5 reviewer | Starting points |
|---|---|---|---|
| O | Opus 5.5 | Astra 6.3 or Sol 6.3 | Incumbent copy and fresh A2 solver |
| G | The GPT model selected for O | Opus 5.5 | Incumbent copy and fresh A2 solver |

Choose one available GPT model for the pair. The [current configuration](../AgenticOR-five/fora.toml#L135) disables tracks by default and lists Sol 6.2 as a fallback. For a paired run, enable tracks, use `cross_reviewer = "opposite"` and verify actual model IDs. Sol 6.3 requires a verified route. A fallback to a different pairing starts a separate recorded experiment.

Bind each review to the artifact hash, parent, author, reviewer and evidence. Reject self-review through aliases or fallbacks. A separate opposite-model context audits A5's test logic. Keep author conversations, populations and sealed tests isolated. Missing independent review places the affected candidate on hold.

```mermaid
flowchart TD
    S["Freeze problem, budget and eligible incumbent if available"]
    S --> O["O · Opus authors, GPT checks"]
    S --> G["G · GPT authors, Opus checks"]
    O --> OI["Improve incumbent copy"]
    O --> OF["Develop fresh solver"]
    G --> GI["Improve incumbent copy"]
    G --> GF["Develop fresh solver"]
    OI --> F["Freeze reviewed finalists"]
    OF --> F
    GI --> F
    GF --> F
    S --> I["Unchanged incumbent control"]
    I --> V["Compare on common unseen validation cases"]
    F --> V
    V --> D{"First eligible finalist or reproducible improvement?"}
    D -->|No| K["Keep eligible incumbent or mark unresolved"]
    D -->|Yes| C["Freeze one winner and run C5 in Docker"]
    C -->|Pass| P["Publish exact hash and build local package"]
    C -->|Fail or incomplete| K
```

1. **Recover the incumbent.** Load its original candidate, reviewed formulation, optional A4 module and loader version. Verify that assembly reproduces the pinned bytes. A legacy `solve.py` without editable source can still serve as a replay control after qualification. A2 can generate a migration as a new candidate. Never append a second loader.
2. **Build the fresh alternative independently.** A1 and A2 complete C0–C2 without seeing the incumbent implementation. A6 probes both starting solvers on training cases. Without an incumbent, both tracks proceed with fresh development.
3. **Evolve each compatible parent.** A3 improves the algorithm and A4 investigates mathematical changes. Compare the unchanged parent (B), algorithm change (H), mathematical change (C) and combination (HC) within each parent. Record why any variant was skipped. A2 integrates changes and A5 checks them at C3 and C4.
4. **Freeze the shortlist.** Use development results to nominate at most one reviewed candidate per starting point per track. Deduplicate by exact hash. Add the unchanged incumbent once. Close both tracks before opening common validation.

Use one declared budget per problem across both tracks and starting points. Reserve enough time for the full comparison, repeats and Docker replay before search. If time is short, reduce the shortlist using development evidence before opening validation. Record unused or reassigned compute. Never drop difficult cases after seeing results.

## 3. Keep development evidence out of the promotion score

The [current coordinator](../AgenticOR-five/fora/coordinator.py#L985) can copy an A6 training failure into regression under a different name. The [current weights](../AgenticOR-five/fora.toml#L48) give that seen input twice the influence of its fresh adversarial twin. Preserve the failure as a required test and give it zero ranking weight.

| Dataset | Owner and allowed use | Share of promotion score |
|---|---|---:|
| Public and tiny | Engine and A5 check format, feasibility, known answers and compatibility | 0% |
| Training and A6 probes | A2–A4 receive diagnostics, including nearby examples generated from the same template | 0% |
| Disclosed regressions and C2 stress | A5 checks known defects and baseline reliability | 0% |
| Ordinary validation | A5 reserves diverse unseen cases typical of the problem | 70% |
| Adversarial validation | A5 independently constructs difficult cases with verified feasible solutions | 30% |
| Final stress at C5 | A5 verifies the single frozen winner on fresh unseen cases in Docker | 0% |

The percentages and counts below are **pilot settings**. Fix them before each experiment. A zero weight removes quality credit. A required feasibility failure still blocks release.

- Reserve at least **three ordinary and two adversarial validation cases**, spanning different sizes and structures. Reserve at least **two additional final cases**. Include difficult choices, tight constraints and applicable optional fields. Record which features each case actually exercises.
- Use independent generator implementations and construction methods. A new seed from the same failed training template is a useful repair test. It does not qualify as independent validation. Require a checked feasible solution for every scored or final synthetic case.
- Record canonical input hashes, generator versions, construction families, seeds, limits, references and exposure history in evaluator-only storage. Check for overlap across tracks, previous attempts and datasets. Changing a filename or JSON key order cannot make an example unseen.
- Freeze the suites before search. Retire a validation suite after one comparison and a final suite after one decision. Disclose failures only after closing the decision, move them into regression and draw fresh suites for the next attempt. Keep sealed details out of shared memory.

## 4. Use one comparison rule for every replacement

Use the same evaluator for [within-run selection](../AgenticOR-five/fora/selection.py#L332), [cross-track comparison](../AgenticOR-five/fora/tracks.py#L336) and [replacement of a published solver](../AgenticOR-five/fora/coordinator.py#L1844). Only the coordinator's final comparison can promote a solver. Earlier screens use development cases.

### Paired measurements

Run each frozen solver on the same cases, resource limits, seeds where supported and repeat schedule. Alternate execution order. Preselect one difficult case from each validation group for at least one repeat. Include startup, preprocessing, output and exit time.

| Outcome | Decision |
|---|---|
| Invalid solution, crash, timeout, missing output or oversized result on a required feasible case | Record a measured failure and block that solver. |
| Host sleep, unavailable runner or missing measurement | Retry the affected comparison under identical limits. If still incomplete, hold the decision. Never compare different denominators. |
| Missing reference, insufficient independent cases or unverified witness | Replace the defective test before opening results or hold the comparison. |
| Confirmed feasibility failure by the incumbent | Suspend its eligibility immediately and apply the no-incumbent rule to the remaining candidates. |

### Scoring and acceptance

Recompute each objective from the decisions. Use the [direction-aware score function](../AgenticOR-five/fora/types.py#L118) with a common reference fixed before evaluating contenders. Average repeats within each case, then average cases within each group. The group weights remain constant when the number of cases changes.

```text
V = mean ordinary validation score
A = mean adversarial validation score
Q = 0.70 × V + 0.30 × A
gain = Q(challenger) − Q(incumbent)
```

For the pilot, calculate each solver's score range across repeats of the same case. Estimate each group's noise as half the largest such range observed for either solver in that group. Use the same 70/30 weighting for combined noise. This heuristic measures repeat variability. The small sample limits what it can tell us about generalization.

1. Require complete evidence, independent reviews, all feasibility gates and at least 5% time remaining on each timed run.
2. Require the ordinary validation gain to exceed `max(0.0002, ordinary noise)` and the combined gain to exceed `max(0.0002, combined noise)`. Reject a drop greater than 0.05 score units on any scored case.
3. Rank qualifying challengers by combined score, then worst case, then runtime margin. Keep an eligible incumbent on an inconclusive comparison or tie.
4. With no eligible incumbent, rank the passing candidates against the fixed references. Send the highest ranked candidate to C5 without claiming an improvement over a missing baseline. If none qualifies, report the problem as unresolved.

**Example.** A challenger gains 4% on a public case and loses 2% on ordinary validation. The public gain contributes zero and the validation loss blocks promotion. If the validation measurement is missing, the decision waits for a valid replay.

## 5. Separate release history from submission eligibility

Extend the [release ledger](../AgenticOR-five/fora/release.py) into one shared registry across worktrees. Key records by problem, specification and checker versions, execution environment and solver hash. Store the exact solver bytes, editable parent artifacts, review records, comparison, Docker evidence and any unresolved defects. Keep historical releases immutable.

| Event | Required action |
|---|---|
| Baseline passes C2 or a track finishes | Save the candidate locally. Only the coordinator can update the shared incumbent. |
| A candidate wins validation | Freeze its bytes. Run C5 on all public cases, required regressions and the fresh final suite in the target Docker image. |
| C5 passes | Atomically publish the hash if the incumbent and eligibility records are unchanged. A concurrent update requires a new comparison. |
| C5 fails or Docker is unavailable | Block a confirmed failure or hold incomplete verification. Keep an eligible incumbent. Never rank runners-up on the opened C5 suite. |
| A6 or A5 confirms a new blocking failure after publication | Suspend the affected hash, invalidate staged packages containing it and add the witness to regression. A failed repair cannot restore eligibility. |
| A previous version is proposed for rollback | Recheck it against the updated regression suite and current release requirements. If no eligible fallback exists, report unresolved. |

The **submission builder** reads a single registry snapshot and stages only the requested problem set in a clean directory. Verify every full SHA-256 against the reviewed and Docker-tested bytes. Record problem, run, parent, version, solver hash, environment digest, review IDs and gate results in a local manifest outside the upload archive. Recheck hashes and eligibility before handing off the package. Refuse incomplete, stale or suspended entries. Upload remains a separate authorized action.

All solver changes, including migrations and repairs, go through the agent workflow under the [Main Track rules](https://frontieror-challenge.com/docs). Human edits apply to the workflow.

## 6. Rollout and acceptance tests

| Order | Implementation area | Acceptance test |
|---|---|---|
| P0 · 1 | `fora/selection.py`, `coordinator.py`, `tracks.py` | With maximization references of 100, scores from objectives `[104, 98]` on public and ordinary validation cannot displace `[100, 100]`. A challenger with `[99, missing]` cannot beat `[100, 90]`. Include the other required cases as ties. |
| P0 · 2 | `fora/release.py`, `coordinator.py`, submission builder | Reproduce a baseline release followed by a confirmed failure and exhausted repair budget. Its hash is absent from every eligible package. Reject a changed file or stale registry snapshot. |
| P0 · 3 | `a5_checker.py`, `a6_adversary.py`, `docker_gate.py` | Reject renamed duplicates and empty final suites. Show that adding training or regression cases cannot increase ranking quality. C5 outcomes cannot reorder finalists. |
| P1 · 4 | `a3_evolution.py`, `coordinator.py`, `tracks.py`, `fora.toml` | Demonstrate both parents in both tracks, one unchanged control, opposite-model reviews and one shared budget. Test a first run without a parent and an import without editable source. |
| P1 · 5 | End-to-end pilot | Compare historical and fresh StockSim and Barnhart candidates under identical limits. Exercise Hoffman with base constraints and Wang with large passenger loads and output-size checks. Use previously exposed failures only as regressions. |

For each pilot, report the unchanged solver hash, selected hash, ordinary and adversarial scores, paired gains, repeat variability, failures, runtime margin, review identities, C5 outcome and reason for keeping or replacing the incumbent. Count problems with no eligible release explicitly. A successful pilot must explain every packaged solver and reproduce every promotion from its saved evidence.
