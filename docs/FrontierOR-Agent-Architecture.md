# FrontierOR Main Track · Six-agent architecture with parallel cross-review

**Design proposal · 19 December 2026 · Planning only**

For each unfamiliar optimization problem, the coordinator starts **two independent development tracks in parallel**. Opus 5.5 leads one and reviews the other. A single GPT model, either Astra 6.3 or Sol 6.3, takes the opposite roles. Both tracks aim to produce feasible, high-quality solutions on unseen instances within the deadline.

| Parallel track | Author (A1, A2, A3, A4 and A6) | Independent checker (A5) |
|---|---|---|
| **O · Opus leads** | Opus 5.5 | Astra 6.3 or Sol 6.3 |
| **G · GPT leads** | The GPT model selected for O | Opus 5.5 |

**Every part must be checked by the other model before it is accepted.** The coordinator compares the reviewed candidates with the last verified solver (the *incumbent*) using the same tests and resource limits. Only the coordinator can replace the incumbent.

[Roles](#1-who-owns-each-decision) · [Parallel workflow](#2-end-to-end-workflow) · [Baseline](#3-from-literature-to-a-working-baseline) · [Independent review](#4-independent-checking-and-critical-feedback) · [Worked example](#5-worked-example-of-the-checkers-report)

[Evolution](#6-two-independent-openevolve-searches) · [Evaluation](#7-evaluation-and-selection) · [Feedback and budget](#8-feedback-memory-and-stopping-rules) · [Main Track](#9-main-track-boundary) · [Pilots](#10-pilot-experiments)

## 1. Who owns each decision?

Each track uses the same six roles. The roles describe responsibilities. The table above assigns the models for each track.

| Agent | Responsibility | Main deliverable |
|---|---|---|
| **A1 · Literature reviewer and formulation author** | Interpret the problem, compare published approaches and write the initial mathematical model | Ranked methods, assumptions, equations and a mapping from problem rules to constraints |
| **A2 · Systems programmer** | Implement the reviewed model, repair failures and integrate compatible changes | Runnable solver, feasible fallback where possible and a mapping from equations to code |
| **A3 · Algorithm evolution** | Use OpenEvolve to improve the solving method under a fixed deadline | Tested changes to construction, repair, search strategies and resource allocation |
| **A4 · OR researcher** | Run a separate OpenEvolve search for stronger models and valid inequalities | Mathematical change, applicability conditions, validity argument and measured effect |
| **A5 · Independent checker and critic** | Derive independent expectations, test the first runnable solver, challenge claims and control unseen tests | Reproducible findings, separate feedback for each owner and a Pass, Revise or Hold decision |
| **A6 · Adversarial instance generator** | Generate diverse, feasible training cases and identify weaknesses in the current approach | Reproducible generators, verified example solutions, difficulty measurements and minimized failures |

A1 owns the original formulation. A4 owns any mathematical change it proposes. A2 owns implementation and integration. A5 can reject work and request repairs. It cannot rewrite a solver it reviews. A6 can challenge a candidate during training but cannot inspect the unseen tests.

Three shared components support both tracks.

- **Coordinator** starts the tracks, controls retries and budgets, freezes versions, compares finalists and preserves the incumbent.
- **Evaluation engine** executes candidates in isolation, runs fixed checks and records measurements. It keeps test inputs, references and scoring code outside the editable search space.
- **Research memory** stores reviewed methods, assumptions, solver versions, results and regression cases. Both tracks start from the same snapshot. New work stays local to its track until both tracks close.

## 2. End-to-end workflow

### Two concurrent tracks per problem

```mermaid
flowchart TD
    P["Coordinator freezes the problem, limits and incumbent"]
    P --> O["Track O · Opus 5.5 authors"]
    P --> G["Track G · Astra 6.3 or Sol 6.3 authors"]
    O --> OC{"Astra 6.3 or Sol 6.3 reviews"}
    G --> GC{"Opus 5.5 reviews"}
    OC -->|Revise| O
    GC -->|Revise| G
    OC -->|Pass| OF["Freeze O finalist"]
    GC -->|Pass| GF["Freeze G finalist"]
    OC -->|Hold| OH["Record O as unresolved"]
    GC -->|Hold| GH["Record G as unresolved"]
    OF --> J["Coordinator closes both tracks"]
    GF --> J
    OH --> J
    GH --> J
    J --> V["Compare finalists and incumbent on common validation cases"]
    V --> S{"C5 · Replacement passes stress tests and package replay?"}
    S -->|Yes| W["Promote one verified version"]
    S -->|No or none eligible| K["Keep incumbent or record problem unresolved"]
```

Choose the GPT model once per comparison and record the actual model identifiers and versions. For example, if Sol 6.3 reviews Opus in O, Sol 6.3 also authors the work Opus reviews in G. Comparing Astra with Sol requires a second paired experiment.

**Configuration note.** The [project configuration](../AgenticOR/frontieror.toml) currently lists Astra 6.3 and Sol 6.2. Verify the Opus 5.5 and Sol 6.3 model identifiers before enabling those routes. A run using Sol 6.2 cannot be recorded as a Sol 6.3 run.

Each track has its own process, work directory, model conversations, candidate files, OpenEvolve populations and checkpoints. The two authoring contexts never see each other’s code, drafts or review notes during search. The same model’s reviewing context is isolated from its authoring context in the opposite track. A track can continue while the other undergoes repairs.

### What happens inside each track

```mermaid
flowchart TD
    P["Statement, schemas and limits"] --> R["A1 proposes a formulation"]
    P --> T["A5 records independent expectations"]
    P --> D["A6 builds diverse training cases"]
    R --> M{"C0 · A5 accepts the formulation?"}
    T --> M
    M -->|Revise| R
    M -->|Pass| B["A2 builds a runnable solver"]
    D --> X["A5 verifies training cases and difficulty"]
    B --> I{"C1 · A5 accepts the first run?"}
    I -->|Model defect| R
    I -->|Code defect| B
    I -->|Pass| Q{"C2 · Baseline passes reviewed tests?"}
    X --> Q
    Q -->|Weak tests| D
    Q -->|Repair| B
    Q -->|Pass| S["Freeze the reviewed baseline"]
    S --> H["A3 evolves the solving method"]
    S --> C["A4 explores mathematical improvements when useful"]
    H --> E["C3 · A5 reviews proposed changes"]
    C --> E
    E --> Z["A2 integrates compatible changes"]
    Z --> U{"C4 · A5 accepts integration?"}
    U -->|Revise| Z
    U -->|Pass| V["Compare B, H, C and HC where applicable"]
    V --> F["Freeze one reviewed finalist for the coordinator"]
```

The two tracks run concurrently. **Within each track**, A3 and A4 start from that track’s frozen baseline and explore different changes. Neither search depends on the other’s latest champion. The coordinator can run the searches concurrently or alternate their compute slots to keep timings comparable.

The first runnable solver triggers C1 immediately, even while A6 is building training cases. C2 waits for the reviewed test suite. When the evidence implicates both the formulation and the code, A5 sends separate findings to A1 and A2, then checks the corrected formulation before A2 revises its implementation.

## 3. From literature to a working baseline

### A1 · Literature review and mathematical formulation

Start from the competition statement and schemas. Use the cited paper, follow-up research and relevant open-source projects to identify methods. If a paper and the challenge describe different variants, record the difference and follow the challenge definition.

For each promising method, answer four questions.

| Question | Evidence to record |
|---|---|
| Does it apply to this variant? | Compare assumptions about splitting, integrality, capacities, timing and optional decisions. |
| Can it fit the available resources? | Record published instance sizes, hardware, stopping conditions and time to a first feasible solution where available. |
| Can the team reproduce it? | Link the paper, section or equation and identify any inaccessible details, proprietary features or licensing concerns. |
| What is the cheapest useful experiment? | State the hypothesis, baseline, success measure and reason to abandon the approach. |

The formulation should specify sets, input parameters, decision variables and domains, objective direction, constraints and output reconstruction. Assign an identifier to every hard requirement. Record whether each proposed model is exact, a relaxation, or a restriction used as a heuristic.

**Method selection.** Prefer a fast constructive method, a mathematical programming baseline and a specialized improvement method when the problem supports all three. Rank them so A2 can build a feasible solution early.

### A2 · Systems programming and integration

A2 maps each requirement to the corresponding model constraint, data structure or feasibility check. A2 also records where the solver reads inputs, converts identifiers, reconstructs decisions and recomputes the reported objective.

| Problem structure | Candidate tools | First experiment |
|---|---|---|
| Linear or mixed-integer model | HiGHS through SciPy or highspy | Compare relaxation size, first feasible solution and final objective. |
| Integer scheduling or logical constraints | OR-Tools CP-SAT | Compare a compact baseline with a problem-specific construction. |
| Custom separation or branching | SCIP through PySCIPOpt, subject to package compatibility | Test a few rounds of root separation before investing in callbacks. |
| Routing or graph search | NetworkX, NumPy and specialized algorithms | Start from a feasible construction and improve it within a deadline. |

Keep input handling, output reconstruction and validation separate from the components that A3 and A4 change. Reserve time for final validation, writing the solution and exiting the process. If there is a known feasible fallback, retain it throughout the run.

A licensed local Gurobi installation may provide an optional development benchmark. Keep it out of the submitted solver and its dependency chain. Record whether each benchmark is a proven optimum, a bound or simply the best feasible solution found.

### A6 · Adversarial generation and difficulty assessment

A6 starts with the statement, schemas and public statistics. It builds reproducible training families, then seeks cases where the baseline loses quality, misses a deadline, exceeds an output or memory limit, or fails to find a feasible solution. A5 checks the generator and the evidence for each family before admitting it.

| Vary independently | Evidence to record |
|---|---|
| Number of decisions, constraints and feasible alternatives | Dimensions, density, choices remaining after simple reductions and forced decisions |
| Tightness, optional constraints, symmetry and connectivity | Which legal variants were exercised and which remain untested |
| Cost distributions and competing solutions | Distinct feasible solutions with different costs where possible, an exact tiny answer or a justified bound |
| Input and output scale | Serialized input and solution sizes, peak memory, time to first feasible solution and total runtime |

Use the schema to exercise legal optional fields even when the public example leaves them empty. Keep a known feasible solution separate from the solver input and have the evaluator check it. A verified example establishes feasibility. Only a proof or certificate establishes optimality.

If both solvers immediately reproduce a planted solution, vary the structure and generate a contrasting case before drawing conclusions. A large file or a different random seed alone says little about difficulty. Retain a valid case that defeats every candidate, reduce it to a reproducible failure and return it to A2 for repair. A5 separately controls validation and unseen stress cases.

## 4. Independent checking and critical feedback

### How A5 stays independent

A5 first receives the original problem, schemas and resource limits in a separate context. Before seeing A1’s model, A2’s code or a published checker implementation, it records the required invariants, hand-checkable instances and expected outcomes. The coordinator freezes this record. It then compares these expectations with the model, the actual decisions and the execution trace.

A5 should use an independent calculation for the objective and key invariants. Reusing the solver’s own load calculation, indexing convention or objective routine can reproduce the same bug in both places. Run the published competition checker on supported instances whenever available. If the two checks disagree, preserve the evidence and investigate the discrepancy before accepting the candidate.

### Cross-review of each deliverable

The coordinator assigns reviewers by the **actual author of the version under review**. For A1, A2, A3, A4 and A6, the opposite model acts as A5. The rule applies to each completed part, including changes made during repairs.

| Work being accepted | What the other model checks |
|---|---|
| A1’s method brief and formulation | Assumptions, omitted rules, mathematical domains and reconstruction of decisions |
| A2’s baseline, repairs and integrations | Equation-to-code mapping, first feasible solution, output, resource use and regressions |
| A3’s proposed algorithm change | Reproducible gain over the frozen baseline and preservation of feasibility |
| A4’s formulation, inequalities and separation code | Proof or certificate, assumptions, variable mapping and interaction with A3 |
| A6’s generators and training families | Valid inputs, feasible witnesses, structural diversity and meaningful difficulty |
| A5’s own test definitions, expected answers and findings | An isolated reviewer from the opposite model checks the test logic and reproduces the evidence. The reviewer returns the audit to the coordinator. Neither authoring context can access sealed cases. |

For example, Opus writes a formulation in O. Astra checks it and returns a counterexample. Opus corrects the formulation and Astra reviews the new version. In G, Astra writes its own formulation and Opus checks it independently. When Astra creates an independent test in O, a fresh Opus review context checks that test without access to either authoring conversation. The Opus solver author never receives sealed tests.

Bind each decision to the track, part, parent version, content hash, actual author and reviewer IDs, tests and evidence. Reject a review by the authoring model, even through an alias or a fallback. A changed artifact needs a new review. The coordinator checks the review record against the fixed rubric and replay evidence, which ends the review cycle. Where the reviewers disagree, reproduce the claim with the evaluator or a small exact case. Unresolved disputes stay on Hold.

If the designated reviewer is unavailable, queue the review within budget. A different GPT choice starts a new recorded pairing. Never silently switch the reviewer to the author or mark an unchecked version as verified.

### When to call the checker

| Checkpoint | What triggers it | What A5 examines | Next action |
|---|---|---|---|
| **C0 · Formulation** | A1 proposes a model or a material revision | Missing or overly restrictive constraints, domains, objective and ability to reconstruct a valid output | Return mathematical defects to the author before implementation proceeds. |
| **C1 · First runnable instance** | A2 can execute the first candidate | Actual run, raw output, decisions, recalculated objective and small counterexamples | Send a joint report with separate conclusions for A1 and A2. |
| **C2 · Baseline** | First-instance issues are resolved | Public tests, A6’s difficulty evidence, boundary cases, time to first feasible solution, memory and earlier failures | Freeze a baseline or request repairs. |
| **C3 · Evolution** | A new candidate could replace the incumbent, or a surprising result appears | Regressions, unexplained gains, changed assumptions and resource use | Approve further comparison or send the evidence to A3 or A4. |
| **C4 · Integration** | A2 combines changes or the model gains a new cut family | Validity, variable mapping, interactions and compatibility with the fallback | Admit only compatible changes with adequate evidence. |
| **C5 · Release** | The coordinator selects a candidate for packaging | Clean rerun of the exact package, public tests, held-out tests and dependency checks | Record the release decision or revert to the last verified version. |

The evaluation engine runs inexpensive checks on **every** trial. Preserve the evidence from failed trials and exclude them from promotion. The opposite model reviews every deliverable before acceptance, including any change proposed for integration or promotion. Checkpoints C0–C5 specify when that review occurs. An automated test pass alone cannot approve an artifact.

### First-instance review protocol

1. **Reproduce.** Record the candidate version, input, random seed, resource limits, solver status, raw decisions, reported objective and runtime.
2. **Check feasibility.** Trace each hard requirement against the returned decisions. Recompute the objective independently, including signs, units, penalties and rounding.
3. **Challenge the model.** On tiny cases, use enumeration, a hand proof or an independently constructed exact model. Look for illegal decisions the formulation accepts and legal decisions it excludes.
4. **Isolate the cause.** Compare the statement with A1’s equations, the equations with A2’s implementation, and the internal decision variables with the serialized solution. Minimize any failing example.
5. **Issue the critique.** Give both authors the same evidence and a separate action for each. Record which conclusions are confirmed and which remain hypotheses.
6. **Verify the repair.** Rerun the smallest failing example, a nearby case that should pass, all previous regression tests and the public suite. Preserve the failure as a permanent regression test.

A feasible heuristic can return a worse objective than a proven optimum. Record that as a performance gap unless there is evidence of a correctness defect or an incorrect optimality claim.

### Review decisions

- **Pass** means the stated checks passed for the recorded version. Identify any untested assumptions.
- **Revise** means a specific defect or failed requirement is reproducible. Assign an owner and a retest.
- **Hold** means the evidence is inconclusive, a validity argument is incomplete or independent checks disagree. Preserve the incumbent while investigating.

A5 can reject a candidate or request a repair. It cannot edit the solver or relax a test to obtain a pass. If a test itself is wrong, record the correction against the original requirement and rerun every affected candidate.

## 5. Worked example of the checker’s report

**Pilot problem** — [FrontierOR’s unsplittable multicommodity flow problem, barnhart2000](https://frontieror-challenge.com/problems/barnhart2000). Each accepted commodity must follow one physical path. Rejection incurs a penalty. The numbers and failure below are hypothetical and serve as a design exercise.

### A two-path counterexample

One commodity has demand 8 from source S to destination T. It can travel through A or B. Each of the four directed arcs has capacity 5. Rejection costs 3 per unit of demand. Physical travel is free.

```mermaid
flowchart LR
    S["Source S"] -->|5| A["A"]
    S -->|5| B["B"]
    A -->|5| T["Destination T"]
    B -->|5| T
```

A candidate sends four units through each path and reports cost zero. Every arc satisfies its capacity, and total flow balances. Yet neither path can carry eight units. The only valid decision is rejection, with cost $8 \times 3 = 24$.

### What the two authors receive

| Review field | Finding |
|---|---|
| Decision | **Revise.** The proposed physical flow splits one commodity. |
| Confirmed evidence | Both paths have bottleneck capacity 5. The candidate uses both and claims cost zero. The valid optimum is 24. |
| Feedback to A1, formulation author | Inspect whether the model permits two positive path flows for one accepted commodity. Show exactly which equation enforces a single path, or revise the formulation. |
| Feedback to A2, programmer | Inspect variable domains, solver mode and path reconstruction. Report the raw path variables before rounding and serialization. Confirm that an LP relaxation was never exported as a feasible integer solution. |
| Attribution | If A1 allowed fractional splitting, the model needs repair. If A1 specified a single binary path and A2 relaxed it or decoded it incorrectly, the implementation needs repair. Both faults can coexist. |
| Retest | The original case must reject at cost 24. Raise both capacities on the path through A to 8. Acceptance on that path is now feasible and optimal at cost zero. A valid heuristic may still reject, which is a quality issue. |

For a path formulation, let $P_k$ be the available physical paths for commodity $k$, $y_{kp}$ indicate use of path $p$, and $r_k$ indicate rejection. The checker should be able to locate the following condition or its equivalent.

$$
\sum_{p \in P_k} y_{kp} + r_k = 1,
\qquad y_{kp}, r_k \in \{0,1\}.
$$

If A2 deliberately uses a restricted path pool, the report should identify that restriction. It can yield feasible solutions while missing the global optimum. A proof of optimality for the restricted model alone cannot establish optimality for the full problem.

## 6. Two independent OpenEvolve searches

Each track can run two searches. A3 and A4 have distinct populations, objectives, prompts, allowed changes, budgets, random seeds and checkpoints. They use the same verified baseline within the track. A3 holds the formulation fixed and A4 holds the solving method fixed wherever applicable. Both compare against the baseline before integration. Keep the mathematical specification, test definitions, objective recomputation and selection rules outside the editable search space.

### A3 · Improve the solving method

A3 searches for better feasible solutions within a fixed deadline. Start by evolving one component at a time so the evaluator can attribute gains to a specific change.

| Level | Examples | When to explore |
|---|---|---|
| Parameters | Neighborhood size, restart frequency, split of time between phases | Establish a quick baseline for sensitivity. |
| Components | Path generation, repair rules, move selection, warm starts | Prioritize this once a reliable baseline exists. |
| Overall strategy | Combine local search and a restricted mixed-integer model | Try when smaller improvements plateau and the budget permits. |

For the pilot, A3 could compare commodity ordering, alternative path generation and rerouting an accepted commodity to make space for a more valuable one. The main measures are checked rejection cost and time to the first feasible solution.

### A4 · Improve the formulation and find cuts

A4 begins with established valid inequalities and evolves how to find violated members of those families. It may also explore symmetry breaking, variable fixing, preprocessing, decomposition, bounds and extended formulations. If there is no useful relaxation or mathematical improvement to pursue, the coordinator can redirect the budget to A3.

**Example from the pilot.** Let $x_{ka}$ indicate whether commodity $k$ uses arc $a$, $d_k$ denote demand and $u_a$ denote capacity. The arc has a knapsack constraint.

$$
\sum_k d_k x_{ka} \le u_a.
$$

A set $C$ of distinct commodities with $\sum_{k\in C}d_k > u_a$ cannot all use the arc. Therefore the following cover inequality is valid for every integer solution.

$$
\sum_{k\in C}x_{ka} \le |C|-1.
$$

For capacity 10 and demands $(4,4,4)$, the fractional point $(1,1,0.5)$ uses exactly 10 units. The cover inequality limits the sum to 2 and removes that point because $2.5 > 2$. This example illustrates a known family discussed by [Barnhart, Hane and Vance, Sections 4.1–4.2](https://transp-or.epfl.ch/courses/Gendron2016/Papers/BarnhartHaneVance2000.pdf#page=7).

A4 can evolve which arcs to inspect, how to form candidate sets, which violated cuts to add and when to stop separating. For a path-based model, recover $x_{ka}$ by summing the selected path variables for commodity $k$ whose paths contain arc $a$. If new paths are generated later, their coefficients must also be represented in the active cuts.

**Keep validity separate from performance.** A fixed validator checks the commodity IDs, strict capacity excess, model mapping and violation at the current LP point before constructing a cover row. A5 reviews the validator and its assumptions. If a variable has no verified mapping, put the affected cut on Hold and exclude it from the solver. Record checked, violated and unverifiable comparisons per instance. Repeat validation on the integrated solver because its mapping may have changed. Stronger bounds alone do not justify slower or worse feasible solutions.

### Admission of a new inequality family

For a proposed inequality $\alpha^T x \le \beta$ and the original integer feasible set $X$, consider the maximum violation.

$$
v^* = \max_{x\in X} \left(\alpha^T x - \beta\right).
$$

- A feasible point with positive violation disproves validity on that instance. Save the witness and return it to A4.
- A certified upper bound of at most zero establishes validity for the checked instance and model. A time-limited search that merely finds no violation leaves the question open.
- A general family needs a proof covering its stated assumptions or a sound certificate for each use. Until then, label it a research hypothesis and keep it outside the verified solver.

## 7. Evaluation and selection

### Four-way comparison

Within each track, run the following experiments on the same instances, random seeds where applicable, hardware limits and wall-clock budgets. Include all preprocessing, cut separation and output time. Start each experiment from a clean state.

| Candidate | A3 change | A4 change | What it tells us |
|---|---|---|---|
| B | Off | Off | Performance of the verified baseline |
| H | On | Off | Effect of algorithm evolution alone |
| C | Off | On | Effect of mathematical strengthening alone |
| HC | On | On | Whether the two improvements work together |

A2 checks compatibility before combining changes. For example, if H uses a different variable representation, A4 must supply a valid mapping before C can be applied. Skip incompatible combinations and record the reason.

### How the coordinator chooses a winner

1. **Freeze one finalist per track.** Use the reviewed training and regression results to choose among B, H, C and HC. Record any skipped combination. If no version qualifies, close that track as unresolved. Keep the other track running within its budget.
2. **Run a paired comparison.** Identify the frozen finalists and the incumbent by anonymous IDs. Replay them on the same withheld validation cases, with the same seeds, references, hardware and full per-instance limits. If only one track has a finalist, compare it with the incumbent and record the missing track.
3. **Check correctness and reliability first.** Block a replacement with an unresolved correctness defect, invalid or unverifiable cut, failed public case, missing output or failure on a required known-feasible regression. Report crashes, timeouts, peak memory, time to first feasible solution, variability and worst regressions. Count failures as zero wherever a score is computed.
4. **Rank eligible solvers.** Recompute objective values from the returned decisions. Use a fixed, direction-aware reference for each case, shared across both tracks. Compare mean quality, then runtime and dependency simplicity when quality and reliability are comparable. Keep the incumbent if there is no reproducible gain in reliability or quality.
5. **Verify the proposed replacement.** A5 reviews the finalist and runs C5 using a fresh sealed stress suite and the exact package in the target Docker environment. Verify the solver hash, dependency compatibility, public replay and review records. On failure, preserve the incumbent and return the finding for repair. If no baseline qualifies, report the problem as unresolved.

Only the coordinator writes the winning solver to `algorithms/<slug>/solve.py`. Each track writes to a separate run directory. Record the selected candidate’s source, versions, checks and decision together. An approved local package is ready for human review. Upload remains a separate action.

Training can use fast proxy measures, including LP improvement per second, violation found per separation round and time to a good incumbent. Promotion depends on end-to-end feasible results. Local estimates cannot predict the official score exactly.

### Data separation

| Data | Purpose | Access |
|---|---|---|
| Official public instances | Compatibility, feasibility and repeatable comparisons | Both tracks through the evaluator |
| Tiny cases and disclosed regressions | Check known answers, boundaries and past failures | A5 derives expectations independently. Both tracks can use released regressions. |
| Synthetic training cases | Challenge solvers during repair and evolution | A6 generates them within each track. Authors receive training diagnostics. |
| Validation cases | Compare frozen finalists and the incumbent on common inputs | A5 and the coordinator reserve them before search. Neither track can tune against them. |
| Held-out stress cases | Final check on unseen distributions and edge cases | Isolated A5 contexts and the coordinator keep them outside search, A6 and shared memory. |

Before search, the two A5 contexts independently propose cases and cross-check each other’s expected results. The coordinator removes duplicates and freezes one common validation suite and a separate stress suite. Keep the seeds, expected outputs and references in evaluator-only storage. Once a withheld failure is disclosed for repair, turn it into a regression test for both tracks and replace it with a fresh unseen case. Competition-private instances stay outside the development workflow.

## 8. Feedback, memory and stopping rules

The coordinator sends A5’s report to the formulation author and A2 after the first run, even if the result passes. For later changes it also sends the relevant findings to A3 or A4. A report should distinguish direct observations from hypotheses about their cause.

| Finding | Lead owner | Evidence required to close it |
|---|---|---|
| A legal choice is missing or an illegal choice is permitted by the model | A1, or A4 for a new formulation | Corrected mathematical argument and a case demonstrating the change |
| Code diverges from the reviewed equations | A2 | Corrected solver version, raw decisions and regression results |
| Feasible solutions are consistently weak | A3 | Paired objective comparisons under equal time limits |
| An inequality removes a valid integer point | A4 | Withdraw the inequality, preserve the witness and review the corrected proof |
| A stronger relaxation slows the full solver | A4 with A2 | Full runs with and without separation, including its time cost |
| A generator produces trivial, invalid or repetitive cases | A6 | Corrected generator, verified examples and a contrasting case reviewed by A5 |
| A known-feasible case yields no valid output | A2, with A1 if the formulation is implicated | A verified feasible solution within the limit, followed by regression and fresh stress tests |
| A surprising gain disappears on rerun | A5 with the evaluation engine | Replication record, objective recomputation and attribution of the difference |

**Minimum review record.** Identify the problem, track, role, author and reviewer model IDs, formulation version, solver hash, test ID, seed and limits. Record the expected and observed behaviour, smallest reproducible witness, affected requirement, severity, owner, proposed retest and decision. If a change affects the formulation, review the revised equations before accepting the resulting code.

### Shared memory across problems

- **Literature** stores source links, variant assumptions, supporting sections and evidence quality.
- **Algorithms** stores successful components, dependencies, resource profiles and the instance types on which they worked.
- **Mathematics** stores formulations, proofs, variable mappings and assumptions required for reuse. Keep conjectures separate from validated results.
- **Failures** stores reduced counterexamples, failed methods, root causes and tests that prevent recurrence.
- **Experiment history** records parent versions, prompts, settings, seeds, evaluation results and the reason for each promotion or rejection.

A1 consults relevant memory at the start of a new problem. A5 checks whether the assumptions still hold before admitting a reused proof or method. Publish new findings to shared memory only after both tracks close. Exclude sealed validation and stress data, including any clues in prompts or logs.

### Budget and stopping policy

Set one development budget per problem across both tracks. For example, with a 50-minute wall-clock limit, both tracks start together and share the same finish time. Reserve time for paired validation, the sealed stress suite and exact Docker replay before allocating search time. Give both tracks comparable model-call, token, CPU-time and repair allowances. Record actual consumption separately.

Run model work in parallel. Isolate timed trials on equivalent resources or alternate them on the same machine. Reserve usage for in-flight requests so concurrent calls respect the total cap. If the remaining budget cannot support a useful A4 experiment, redirect that allocation to feasibility, A3 or verification and record the decision.

- **Fast agreement.** If both seeds or both tracks agree quickly, ask A6 to check for forced choices, missing constraint variants and cases with competing feasible decisions. Seek a contrasting case or a certificate of optimality for the tested instance. Agreement alone cannot justify skipping search.
- **Repeated failure.** If all candidates fail a known-feasible case, preserve the incumbent, log the failure and send it to A2. Ask A1 to revisit assumptions if repairs keep failing. A5 requires a regression pass before reconsideration.
- **Plateau.** Use training progress and a fixed patience limit to pause a search or switch to another method. Keep the final validation and stress suites sealed during these decisions.
- **Deadline.** Stop new experiments in time to verify the incumbent and any eligible finalists. A pending review remains on Hold. A problem with no verified baseline remains unresolved.

## 9. Main Track boundary

The six roles in both tracks operate during development. Each competition solver must run independently on an unseen instance. The points below summarize the published rules as reviewed on 19 December 2026. The checkpoints, role assignments and experiments above are team design choices.

| Published constraint | Architectural consequence |
|---|---|
| [Algorithms and revisions must be produced by the workflow](https://frontieror-challenge.com/terms) | Humans may improve the workflow. Route solver repairs through the agents and preserve the change history. |
| [The Main Track sandbox has no network, 2 vCPUs and 4 GB of RAM](https://frontieror-challenge.com/docs/main/submission-format) | Package a standalone Python solver for each problem. Keep model calls, literature retrieval and OpenEvolve in development. Use only permitted open-source dependencies. |
| [Each instance has a 10, 60 or 300 second limit](https://frontieror-challenge.com/docs/problems) | Treat the deadline as an input. Leave a margin for output and process exit. Practice instances have a 60-second limit. |
| [Public instances run first and a failure gives the remaining instances of that problem a score of zero](https://frontieror-challenge.com/docs/main/scoring) | Run every public case before promoting a release. Only private instances contribute to the official score. Problems receive equal weight. |
| [Stage 1 checkers are published and Stage 2 checkers remain private](https://frontieror-challenge.com/docs/problems) | Retain A5’s independent tests even when a published checker is available. |
| [Stage 1 permits one submission per weekday and at most five per weekly round](https://frontieror-challenge.com/terms) | Use offline evaluation for experimentation. Reserve official submissions for complete, reviewed candidates. |
| [Main Track finalists also provide framework source](https://frontieror-challenge.com/docs) | Preserve the framework and its configuration from the start. Follow the final verification requirements when published. |

## 10. Pilot experiments

Run both directions on the same problem in each pilot. Record the model pair, wall time, compute and token use, failed cases, review decisions and final selection. Preserve rejected candidates for diagnosis without replacing the incumbent.

### Barnhart · Mathematical correctness and attribution

Use **barnhart2000** to test the formulation review, the counterexample in Section 5 and the four-way comparison. Use a reviewed mixed-integer baseline with a cut hook for the cut experiment. Keep a pure routing heuristic as a separate comparator.

| Milestone | Decision the team should be able to make |
|---|---|
| A1 and A5 interpret the problem independently | Can the checker distinguish an unsplittable path from a feasible split flow? |
| A2 generates the baseline | Does the first-run report locate a defect in the equations, the solver or output conversion? |
| A6 varies demand, capacities, path alternatives and rejection costs | Do the cases distinguish a feasible fallback from a competitive routing strategy? |
| A3 and A4 evolve independently | Can each improve on its own track’s baseline without changing the tests? |
| A2 integrates and A5 reviews | Which of B, H, C and HC delivers the best verified result within the deadline? |
| The coordinator compares tracks | Does either finalist outperform the incumbent on common validation cases and pass the sealed release checks? |

### Hoffman · Feasibility under stress

Use **hoffman1993** to test the decision to stop early. The previous public and generated cases were solvable by forced choices alone. The generated case had 80,729 legs, yet agreement on it gave no evidence about the ability to search among competing rotations.

1. Add the known-feasible local case with 1,024 flight legs, 12,000 rotations and four bases to the regression suite. The earlier HiGHS candidate exited without a verified partition and the CP-SAT candidate returned an empty result. This reproduces a local failure. The precise cause of the private crash remains unknown.
2. Have A6 vary the number of choices per leg, the proportion of forced assignments and the tightness of base constraints. Verify the witness independently and keep it out of the solver input.
3. Require each candidate to return a verified partition before comparing costs. Measure the time to that first partition. If both fail, A5 requests repairs and the coordinator preserves the incumbent.
4. Give the finalists fresh, sealed cases from A5 and replay the exact release package in Docker. Only a passing candidate can replace the incumbent.

### Rollout order

| Priority | Deliverable | Evidence of readiness |
|---|---|---|
| P0 | Two parallel tracks, cross-review and A5’s first-run protocol | Each direction catches a planted defect. A same-model approval or stale review blocks promotion. |
| P0 | A6, separate test sets, cut validation and revised stopping rules | The Hoffman regression defeats premature stopping. An unmapped cut is held for review. |
| P1 | Independent A3 and A4 searches, four-way comparison and research memory | The Barnhart pilot attributes gains to individual changes and preserves reproducible evidence. |
| P2 | Adaptive scheduling across problems | More verified improvements fit the same total budget while both tracks retain equal comparison conditions. |

### Further reading

- [FrontierOR white paper](https://arxiv.org/abs/2611.26171) and [official starter walkthrough](https://frontieror-challenge.com/docs/main/example-code) for the competition workflow and evaluation interface.
- [OpenEvolve repository](https://github.com/algorithmicsuperintelligence/openevolve) and [configuration guide](https://github.com/algorithmicsuperintelligence/openevolve/blob/main/docs/configuration.md) for population search, evaluation metrics and diagnostics.
- [Evolution of Heuristics, ICML 2024](https://proceedings.mlr.press/v235/liu24bs.html) for research on evolving heuristic ideas and programs together.
