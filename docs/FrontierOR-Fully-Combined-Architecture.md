# FrontierOR · Fully combined architecture

**Proposed design for the Main track** · 24 December 2026 · Implementation baseline `AgenticOR-five` at `fcca949`

**One problem has one formulation, one working baseline, one development portfolio and one release decision.** Opus 5.5 and GPT-6.3 Astra take tasks from the same queue. Either can extend a solver that the other wrote. The coordinator assigns each change to one writer and its review to the opposite family. A model owns a task only until that task closes.

This replaces the two writer pipelines in the [earlier review](FrontierOR%20combined%20team%20-%20review%20and%20revised%20design.md). It keeps the [original proposal's](Combining%20the%20two%20FrontierOR%20teams%20into%20one.md) collaboration goal. The new review policy below is part of this proposal. Production code and existing approvals remain unchanged.

## One run per problem

```mermaid
flowchart TD
    P["Opus + Astra · one coordinator, task queue and budget"]
    P --> F["A1 · shared formulation and ranked strategies"]
    F -->|C0| B["A2 · construct, recover or repair a baseline"]
    B --> G{"C1 and C2 pass and all known blockers cleared?"}
    G -->|Formulation defect| F
    G -->|Implementation defect| B
    G -->|Yes| S["Freeze shared baseline B"]
    S --> H["A3 · heuristic evolution"]
    S --> M["A4 · cuts, decomposition and prices"]
    H -->|C3| I["A2 · integrate reviewed components"]
    M -->|C4| I
    S --> V["One development portfolio"]
    I -->|C3 on changed solver| V
    V -->|Another strategy justified and time remains| B
    V -->|Freeze shortlist| Q["One sealed comparison"]
    Q -->|Selected challenger| R["C5 · replay exact solver and verify review coverage"]
    R -->|C5A passes| W["Register one qualified solver"]
    Q -->|No qualifying challenger| K["Keep eligible incumbent or flag fallback"]
    R -->|Failure or hold| K
    P -.-> A5["A5 · private verification throughout"]
    P -.-> A6["A6 · development stress tests throughout"]
    A5 -.-> G
    A5 -.-> Q
    A5 -.-> R
    A6 -.-> G
    A6 -.-> V
```

### What changes hands

For example, on a crew scheduling problem, the two models can improve the same exact-cover solver in a single run. These assignments illustrate one possible schedule.

| Task | Writer | Reviewer | What the next task receives |
| --- | --- | --- | --- |
| A1 formulates mandatory coverage and base limits | Opus | Astra | One approved formulation with constraint IDs |
| A2 builds a feasible constructor | Astra | Opus | Baseline `B` with a complete feasibility check |
| A3 adds removal and exact repair of conflicting rotations | Opus | Astra | Heuristic `H` derived from Astra's `B` |
| A4 relaxes coverage equalities and derives prices | Astra | Opus | Reviewed prices, sign conventions and recovery procedure |
| A2 adds price-guided removal to `H` | Astra | Opus | Hybrid `HR` retaining the original unpriced repair |
| A5 checks the frozen finalist | Both in fresh sessions | Coordinator checks the evidence | Release decision under the declared policy |

Here Astra builds the baseline, Opus improves its search, and Astra integrates that improvement with the mathematics. One candidate contains both models' contributions. Neither model produces a separate team winner.

## The six roles

### A1 · Mathematical formulation and strategy selection

Both models inspect the statement and schemas independently before seeing each other's proposals. They contribute to one literature dossier. A designated writer reconciles variables, constraints, objective direction, tolerances, decision encoding and recovery rules. The other checks the resulting formulation at C0. Resolve disagreements against the statement and tiny examples before building.

| Strategy family | When to choose it |
| --- | --- |
| Exact optimization | The model fits the time and memory limits, or a small exact subproblem can repair a larger solution. |
| Constructive heuristics | A legal answer can be built quickly and improved later. |
| Local search | Feasible changes are cheap to evaluate incrementally. |
| Adaptive large neighbourhood search (ALNS) | Improvements require removing and rebuilding groups of linked decisions. |
| Lagrangian decomposition | Relaxing named coupling constraints leaves tractable subproblems and a credible recovery procedure. |
| Hybrid matheuristics | A tested heuristic can benefit from exact repair, valid cuts or approved dual guidance. |

Rank methods by the chance of obtaining a legal answer within the limit, then expected quality, cost and diversity. Each plan names a construction, legal moves, assumptions, stop rule and test against the baseline. The coordinator starts the most promising feasible plan. It can request a genuinely different challenger when the current method stalls or misses important cases.

### A2 · Feasible baseline, recovery and integration

Keep an eligible incumbent immutable as a comparison control. Use a reproducible editable copy as the working baseline when it passes current checks. Otherwise repair a compatible recorded seed or build from the formulation. With no usable seed, start fresh. A proposed fresh alternative gets the specification and approved development evidence in a clean session, without incumbent source.

C1 checks the interface, a public example and tiny cases. C2 exercises all public cases, required regressions, witnessed development gates, private stress tests and resource limits. Save the first complete validated answer before optimizing. Recompute the original objective, preserve a valid answer through failed moves, and reserve time to serialize and exit. Freeze the baseline only after the required checks pass.

After two occurrences of the same confirmed failure without progress, switch the writer or strategy. The new writer receives the last approved version, exact failing inputs that may be disclosed, and structured diagnostics. A failed draft can inform diagnosis but cannot become a parent. Retain up to four attempts per repair line within the shared budget. Route a mistaken model back to A1.

### A3 and A4 · Parallel work on the same baseline

| A3 · Heuristic evolution | A4 · Mathematical optimization |
| --- | --- |
| Evolve removal and repair operators, neighbourhood sizes, acceptance policies, weight adaptation and restarts. | Find valid inequalities, test separation routines, design Lagrangian relaxations and decompose subproblems. |
| Reward feasibility progress until a legal answer exists. Then measure objective improvement per second, stability and time margin. | Specify coupling constraints, multiplier signs, recovery and stopping. Use prices to guide neighbourhood selection. Only proved bounds may prune search. |
| C3 checks changes against the reviewed parent, protected code boundaries and development results. | C4 checks general validity and assumptions in the receiving formulation. A sample of passing cuts cannot establish a proof. |

Use short, bounded search phases. Both families may contribute to the same search over successive phases. At a phase boundary, either model can continue from a reviewed improvement. A3 can exploit approved A4 prices, and A4 can investigate bottlenecks exposed by A3. Preserve independent variants for comparison. Skip inapplicable work and return unused capacity to the queue.

### A5 · Verification from formulation through release

Before seeing any candidate, two isolated A5 sessions derive expectations, tiny cases and independent verifier implementations from the specification. Audit each kit with the opposite family. A5 may repair its test logic under review and never edits solver code. An unresolved verifier defect holds affected decisions.

Use the published checker where available. Without one, require the two verifiers to agree on feasibility and the objective recomputed from the decisions before a result enters ranking. Test both with enumerated tiny cases, invalid decisions and incorrect reported objectives. Disagreement triggers bounded automated diagnosis, then a hold if unresolved. A solver's own objective cannot establish its score.

### A6 · Adversarial development testing

Both models contribute complementary generators to one coverage plan. Vary size, density, tightness, optional constraints, symmetry and misleading choices. Test the baseline before expensive search, then probe promising variants within the development deadline.

When a solver fails a valid case with a verified feasible witness, add the case to the shared required list, advance its version, and recheck every affected candidate and control. A previous pass remains incomplete until the new input is covered. A quality gap becomes training evidence. A checker crash, missing measurement or provider outage triggers a retry or hold. None counts as a solver defect by itself.

## One portfolio and one comparison

A2 combines components whose inputs, variable meanings, constraints, objective and time contracts match. Validate the resulting solver again. Preserve the parent so a bad integration cannot erase a good candidate.

| Variant | Candidate |
| --- | --- |
| B | Frozen feasible baseline |
| H | B with A3's heuristic improvements |
| C / HC | Approved cuts added to B or H where applicable |
| R | A4 relaxation with recovery to a feasible solution |
| HR | A3's ALNS with A4's prices, plus an unpriced fallback |
| Fresh | A different strategy built from the shared formulation when justified |

1. **Develop.** Measure eligible variants on matched development inputs, seeds and limits. Compare adaptive and fixed weights. Require hybrids to beat their relevant component controls and, for HR, pricing disabled. Keep the stronger parent when integration adds no measured value.
2. **Freeze.** Nominate up to four distinct new candidates across the whole portfolio, subject to the reserved comparison time. Include the unchanged eligible control and qualified historical candidates under the existing admission rules. Deduplicate exact bytes. Stop all edits.
3. **Compare once.** A5 owns fresh, sealed ordinary and adversarial suites from both generators. Freeze before search, check for exposure again before use, measure every contender under the same conditions and retire after the decision. No writer sees validation inputs or results while developing. Use the existing local score `Q = 0.70 V + 0.30 A`. Require ordinary and combined gains above measured noise, the existing worst-case and runtime protections, and all hard gates. Missing evidence holds the decision.
4. **Release.** With no eligible incumbent, choose the strongest fully passing solver without claiming a gain. Otherwise an inconclusive result keeps the eligible incumbent. A confirmed feasibility failure suspends it. Only the selected challenger proceeds to native and Docker replay of the exact bytes on all public cases, the required regressions and a fresh final suite. No retuning or reranking after C5. If no eligible solver remains, record a clearly flagged fallback.

## Approval for a solver written by both models

**Design choice for the two-model team** · Require independent review of each accepted change. A mixed-author solver receives the distinct status `cross-reviewed`. Neither author can independently approve the whole solver. This is a change to the project's [current release rule](../AgenticOR-five/fora/coordinator.py#L7039) and offers weaker independence at the whole-program level.

- Record the actual writer and reviewer, model call IDs, parent hashes, complete change, resulting hash, checkpoint, evidence and protocol for every accepted transition. One writer owns each change, including integration glue. Both families can author different changes in the same solver.
- Before a handoff, the opposite family reviews the complete change in a clean session. A single writer's private mutations may be reviewed as one net change from a known parent. Split oversized changes into completely reviewed parts. A hash alone cannot prove review coverage.
- At C5A verify every parent and merge back to an approved root. Both models separately critique the final program and interactions. Either may veto. Missing coverage, stale parents, failed checks, unexpected model substitution or unavailable review holds the candidate. Deterministic tests alone never authorize it.
- Retain `independent` only for a complete review by a family outside the author set. A third, non-author family can provide that assurance for mixed code if explicitly configured. Under the existing protection a cross-reviewed candidate cannot displace an independently approved incumbent. Identify this before shortlisting and measure such candidates separately if necessary.
- Carry review status through historical rechecks, rollback, registry and package verification. Keep a stronger authorization on identical bytes. Experimental artifacts stay outside production and fallback discovery. The pilot makes no publications.

## Scheduling and shared state

One coordinator owns the task queue, approved artifacts, budget and decision record. Each job names the problem, role, strategy, parent version, required-case version, allowed inputs, deadline and expected result. The coordinator commits a result only against its declared parents. A stale edit returns for rebase, review and retesting. Keep separate private A5 sessions and evaluator storage even though development state is shared.

| Resource | Starting policy for a matched pilot |
| --- | --- |
| A2 development | 32 calls total. Initially reserve 12 for construction and repair, 8 for a different method, 8 for integration and 4 flexible. Reassign optional calls to feasibility first. Charge fixes and handoffs to the same pool. |
| Other roles | Preserve the last run's combined ceilings of 20 A1, 80 A3, 60 A4, 60 A5 and 16 A6 calls, plus 12 generator, 8 literature and 4 audit calls. Account for final approval and fallback separately within the matched overall cost limit. |
| Wall time | For comparison with the last launch, use 540 minutes per problem, capped by the round deadline. Reserve comparison, retries, C5 and approval before development, plus 30 minutes for fallback when needed. Protect 15 minutes of concurrent A3/A4 search per admitted parent when it fits. |
| Provider outage | Give the available model eligible writing or review tasks. Bound pending drafts, prioritize outstanding reviews on recovery, and never let a writer approve its own change. Track retries, tokens, spend and wait time. |
| Round coverage | Prioritize missing feasible baselines across the ten problems. Enforce host memory and worker limits. Package one standalone solver per problem and verify the complete archive. |

These allocations are starting hypotheses. One shared pool replaces per-model quotas. Only development cases, reviewed components and disclosed lessons enter shared memory. Keep private tests, raw reviewer contexts and candidate-bound release evidence with the evaluator.

## Implementation and acceptance

1. Add a versioned combined mode alongside the paired control. Replace author-track dispatch in [paired.py](../AgenticOR-five/fora/paired.py) and [track_lines.py](../AgenticOR-five/fora/track_lines.py) with task assignment, an atomic budget ledger and resumable parent records. Keep the existing paired protocol reproducible.
2. Reuse [strategy selection](../AgenticOR-five/fora/strategy.py), [ALNS](../AgenticOR-five/fora/alns.py), [relaxation](../AgenticOR-five/fora/relaxation.py), [hybrid integration](../AgenticOR-five/fora/hybrid.py) and [matched development comparisons](../AgenticOR-five/fora/ablation.py). Enable the advanced strategy switches explicitly. Adapt the existing review, seed, archive, release and fallback checks to the new provenance model.
3. Prove end to end that either writer can resume the other's approved solver and produce a mixed-author finalist. Test a stale merge, unreviewed edit, late A6 blocker, provider outage, invalid cut, no published checker, validation leakage, attempted review downgrade and fallback bypass.
4. Compare with `fcca949` on Hoffman, Wang, Barnhart and a clean start. Use isolated writable registries, equivalent total budgets and one neutral, fresh evaluation per problem. Score the union of frozen shortlists on common evidence, select within each design and dry-run C5/C5A for each winner separately. Report eligible coverage, fallback count, quality, time, cost and review status. Repeat before rollout.

**Success means** more problems finish with eligible solvers, or the same coverage and comparable quality cost less, while every required review and isolation check passes. This document specifies the architecture. The combined runner and its performance remain untested.
