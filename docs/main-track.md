# AgenticOR — FrontierOR Main track

[Setup, benchmarks and local release](../README.md)

```mermaid
flowchart LR
    A[Published statement and schemas] --> B[Formulation and algorithm families]
    B --> C[Synthetic cases and independent validator]
    C --> D[Calibrate against published checker]
    D --> E[Generate competing solvers]
    E --> F[Docker training checks]
    F -->|Repair, improve or explore| E
    F --> G[Repeated selection]
    G --> H[Blind and final checks]
    H --> I[One solver per problem]
    I --> J[Review ZIP and exact Docker replay]
```

## Rules and implementation

| Official requirement | How this project handles it |
|---|---|
| [Terms §4](https://frontieror-challenge.com/terms) require workflow-produced algorithms and prohibit hand edits. People may develop the workflow. | [The agent](../harness.py) requests complete Python programs from the problem statement and schemas. Repairs and mutations are model outputs. A fixed starter loader adds the CLI. Reviewers can reject code and improve the workflow. Never patch the solver, its constants or the recorded model response. |
| [Contest inputs and conduct](https://frontieror-challenge.com/terms) restrict portal content to participation unless separately licensed. Private data is confidential. | Use the official API for published data only. Never scrape the portal, reconstruct private cases from scores, share Self-hosted instances, probe the sandbox or interfere with evaluation. Send only competition-appropriate material to a model provider authorized to process it. |
| [Main-track format](https://frontieror-challenge.com/docs/main/submission-format) requires Python, a single environment and open-source dependencies. | We use the pinned starter's Python 3.14 image and no additional packages. Python 3.12 is also allowed. The portal permits compatible open-source PyPI additions within its documented limits. Our narrower [import checks](../policy.py) are a team choice. Neither OpenEvolve nor a remote model is needed at solver runtime. |
| [Sandbox and output contract](https://frontieror-challenge.com/docs/main/submission-format) | Use only the supplied instance. Return a schema-valid JSON object with a numeric `objective_value` of the actual decisions. The starter supplies `--problem`, `--instance`, `--output` and `--time-limit`. Exit successfully before the limit, even if output is already written. The solution limit is 16 MB. |
| [Public checks and private scoring](https://frontieror-challenge.com/docs/main/scoring) | Any public failure can zero the whole problem. We require all cases to pass the published checker, check the recomputed objective and reject missing reports. Public objectives and synthetic ratios are development metrics. Only the portal scores private cases. |
| [Archive layout and size](https://frontieror-challenge.com/docs/main/submission-format) | [Release preparation](../release.py) writes a ZIP with exactly one standalone `<slug>/solve.py` per included open-round problem. It rejects links, unexpected files, stale slugs, unsafe names, more than 10,000 entries, over 256 MB unpacked and an estimated multipart request over 4 MB. The portal also accepts tar and tar.gz. |
| [Round and quota](https://frontieror-challenge.com/docs/main/submission-flow) | Check Main-track membership, active stage, open round, deadline and remaining quota before and after verification. An accepted upload must reach the portal before round close. Limits are per team, four per day in testing and one per day in competition, resetting at midnight EST (10:30 IST). Accepted uploads count even if evaluation later fails. Refused uploads do not count. |
| [Ranking](https://frontieror-challenge.com/docs/main/scoring) | Submit one snapshot. The highest-scoring completed submission per round counts, with ties broken by time share and then submission time. There is no merging of individual problem winners across uploads. Missing problems score zero and require explicit acknowledgement. Skipped rounds count zero. |

## How a solver reaches review

1. **Plan.** [Astra](../harness.py) receives the problem statement, optimization direction, data formats and time limits. The [controller](../adaptive.py) requires variables, constraints, at least three distinct named approaches and a feasibility analysis covering forced decisions, bottlenecks, construction and recovery. These checks cannot establish mathematical completeness.
2. **Calibrate.** Separate Astra requests produce a deterministic case generator and a validator. Both use the same Docker sandbox and source policy as the candidates. The [probe runner](../probes.py) checks that each input is distinct and that the published checker accepts its witness and rejects a schema-valid negative example. The validator must independently classify both and reproduce the witness objective. Some published checkers need per-instance assets. If a new case cannot be checked, the job stops. A witness establishes feasibility only.
3. **Search.** The first slots explore different designs. Later slots improve the strongest training score or try a new family when improvement stalls. Immediate repairs receive bounded diagnostics from multiple training failures. Later designs receive summaries of the stage, input size, time limit, failure category and affected approaches from `training-failures.json`. When two approaches have the same construction failure and no candidate has passed training, the next design focuses on feasibility alone. Only training measurements enter solver prompts. The optional [OpenEvolve sampler](../population.py) changes parent choice.
4. **Select.** Test the first valid candidate, training leaders and any earlier verified solver twice. When training quality ties at the shortlist cutoff, include a representative of each additional tied approach before using runtime to break ties. Each repeat averages objective ratios with the correct optimization direction against the prior solver or first survivor. Prefer the better weaker repeat, then mean quality, worst case and runtime headroom. A prior solver wins a tie. Checker outages and independent-validator disagreements stop the run.
5. **Verify.** Only the frozen winner sees blind cases. It must pass a fresh public replay, and the established Crew and Vehicle Routing regression suites still apply as additional checks. Keep raw prompts, responses, generated cases, validation results and receipts under private `runs/`. These records detect accidental drift.
6. **Release.** The harness reconstructs each solver from its accepted reply, retests on current data and writes a review archive. Replay that exact ZIP on the Mac before any upload. Only standalone solvers go into the ZIP.

| Split | Cases | Solver time limit |
|---|---|---|
| Training | Public cases plus tiny, random, boundary, medium, adversarial and stress cases | Public limits for public cases. Synthetic inputs use the shortest published limit, capped at 10 seconds below 15,000 scalar entries. |
| Selection | Random, adversarial and stress cases, two repeats per finalist | Shortest published limit for the problem |
| Blind | Separate boundary and stress cases | Same limit as selection |

The harness summarizes collection sizes across public inputs and includes the exact JSON output limit. It samples the first nested row for size estimates, so irregular inputs can have larger rows. For collection-based data the harness counts scalar values in generated instances. It requires the medium case to exceed the tiny case and every stress case to exceed the medium case. The stress floor is the largest public entry count clipped to 512–15,000. The counts in `case-sizes.json` measure input size. Review actual decision counts and constraint interactions separately.

For the supported sparse partitioning format, the harness adds shuffled odd components with a single necessary connection, including a four-element connection, and a resource-constrained input. The largest training case exceeds 100,000 choices. Separate 24,000- and 46,000-choice inputs exercise resource constraints during selection and blind evaluation. These tests have independent witnesses and random seeds. The seven fixed Crew regression cases remain outside development.

Generated solvers must define and call `construct_feasible` and `is_feasible`. A diagnostic loader calls the constructor directly in Docker on each synthetic training input and requires the solver's own check to return true. The published checker and calibrated validator must also accept the construction before the harness tests the full `solve` path. Only the standard starter loader is used to score and package the solver. These tests cannot prove feasibility on all unseen inputs. A failed finalist blocks promotion. The optional [recovery workflow](../README.md#recover-a-failed-finalist) starts an independent search with a new seed and rejects repeated evaluation inputs.

After calibration with the published checker, a few dictionary keys from the smallest synthetic training witness illustrate index bases and formatting for the validator and solvers. No corresponding decision values are supplied. Selection and blind examples stay separate.

The harness parses the published Python checker without executing it. It supplies a bounded sample of objective arithmetic and numbered rule descriptions from the module documentation when a corresponding diagnostic label appears in the code. The planner, generator, validator and solvers receive this evidence. For example, Vehicle Routing's published checks forbid the direct pickup-to-delivery move at the same customer even when the load would fit. Matching labels can miss checks or describe inactive rules. Each helper and candidate must still implement its own logic and pass Docker validation.

All generated programs run with the starter's Docker restrictions. The published checker remains authoritative. Independent checks provide a second opinion. The synthetic examples do not guarantee coverage of every constraint or private instance. A new round needs fresh inputs and solver generation.

### How partial designs inform repairs

When no candidate passes training, the controller remembers the design that reached the furthest stage and passed the most checks there. If two approaches fail on the same input at that stage, the next proposal can build on this partial design. The prompt asks for an independent fallback with its own time allowance and one shared feasibility check. The controller records the reference hash in the schedule. A failed proposal cannot enter selection. Its replacement must pass every check from the beginning.

This idea comes from reviewing revision 3's use of a shared verified solution across several search methods. The workflow does not load historical solver code for this repair. It uses only proposals from the current search. Problem-specific stress fixtures remain separate from the solver design instructions.

### Why tied approaches reach selection

In the 20 December Crew benchmark, five candidates had identical objective values on all four original training cases. The runtime tie-break kept three candidates from only two of the four approaches. All three tied again on both selection repeats. The fastest finalist then crashed on two regression inputs.

In a Mac Docker diagnostic with the original source bytes, one excluded candidate passed both of those same inputs in 42.8 and 44.2 seconds. It also passed two separately generated large inputs at the published 60-second limit. With a 10-second training limit it exceeded the deadline on one and crashed on the other. Replaying the original training measurements through the revised shortlist retained all four approaches. The replay explains the change in evaluation policy. Any new solver must still qualify through the full generation workflow.

### Native library compatibility

The published Python 3.14.7 solver image combines OR-Tools 9.15.6755 with highspy 1.15.1. On 19 December 2026 a Shuttle proposal loaded the OR-Tools minimum-cost flow module and then failed to import highspy. We reproduced the missing native symbols in Docker with both import orders for minimum-cost flow and CP-SAT. Each package loaded alone. SciPy's `milp` also loaded with either highspy or the OR-Tools minimum-cost flow module in the tested order.

The source check rejects a program that imports both OR-Tools and highspy, including imports inside fallback functions. This conservative check also excludes programs whose two paths might never run together. The release workflow repeats the check on the winning model response. Revisit this restriction when the published image changes.

## Historical specialized searches

The following two sections describe the legacy controller. Generic generation uses the same case-generation protocol across problems.

### Orienteering search

The [Orienteering workflow](../orienteering.py) asks the model to keep an affordable triangle as a fallback and build variable-length routes. The compact prompts try greedy walks with different tradeoffs between prize and distance. For GPT-6.3 Astra the harness defaults to medium reasoning and gives the model room for iterated local search, route perturbations and exchanges. All executable algorithm code comes from model responses.

Each search generates fresh small Euclidean cases and larger cases with shortest-path distances on random weighted graphs. The job record contains the seed. The published checker and an independent verifier check route validity, travel and prize.

| Phase | Cities | Decision |
|---|---|---|
| Training | 25 and 150 | Send the model prize, stops, travel, budget and timing. Request a repair if a two-stop route leaves a profitable insertion within budget. |
| Selection | 32 and 450 | Test the first accepted seed and up to three training leaders. Record failures separately. Freeze the highest-ranked survivor or stop if all fail. |
| Blind evaluation | 60 and 500 | Test the frozen winner once. A failure stops promotion. |
| Public replay | All downloaded public instances | Check the same solver against the published inputs. Only the Docker workflow can issue a release receipt. |

Selection and blind results stay out of model prompts. The local fraction of prize is useful for comparing candidates on the same cases. A competition score uses a separate reference objective.

### Airline crew scheduling

The [Crew search experiment](crew-tuning.md) compares 25 allocations of initial designs, evolutionary iterations and selection effort. The workflow can set a problem-specific budget in `[agent.overrides.hoffman1993]` in [frontieror.toml](../frontieror.toml).

The public case has 25 candidate rotations. It cannot exercise the cost of a large optimization model. The [crew test generator](../crew.py) builds additional instances from a recorded random seed, including cases with fractional base utilization bounds and cases without single-leg rotations. Each instance contains a feasible partition. The generator shuffles the columns and keeps the witness out of the solver input.

| Phase | Synthetic rotations | Local limit per case |
|---|---:|---:|
| Training, alongside the public case | 2,200, 3,200 and 27,723 | 10 s |
| Selection | 5,000, 42,000 and 44,311 | 15 s |
| Blind evaluation | 9,000 and 50,000 | 60 s |

Training and selection each include a two-leg scheduling case with shuffled leg labels, costs and rotation order. Feasibility depends on keeping a costly connection between two groups. The two phases use different sizes and random draws. The original mixed-length cases and the blind evaluation retain their random sequence.

The published checker verifies coverage, base constraints and objective. The harness also checks that the selected rotation IDs agree with the binary variable values. Only training results go into a revision prompt. The final public replay still uses the original public time limit. Synthetic results measure performance on these generated inputs and cannot establish a private score.

The [Docker replay](../README.md#replay-a-saved-zip-on-this-mac) and local release command add seven repeatable tests after generation. Four cover 18,000–50,000 rotations with different base limits and availability of single-leg rotations. Three preserve cases where earlier solvers crashed despite a feasible schedule.

- The pair case has two groups of 365 flight legs. Only one rotation connects the groups. Each group has an odd number of legs, so any partition into pairs must use that connection.
- The triple case has three groups of 40 legs. An expensive rotation takes one leg from each group. The remaining 39 legs per group can then be partitioned into triples.
- The mixed case has two groups of 167 legs. A single four-leg rotation connects the groups, leaving 164 and 166 legs to pair. Looking only at the even total of 334 legs misses the need for this rotation.

The solver receives only the instance. The regression cases are separate from the blind evaluation.

## Vehicle Routing regression checks

Revision 7 passed the public Vehicle Routing case on this Mac, then failed Constraint 15 on the portal. The search is timed and returned different routes across runs. The submitted solver checked capacity and coverage but could accept a direct move from a pickup to the same customer's delivery. That move is forbidden even if the load stays below capacity.

[Six generated cases](../routing.py) keep locations and distances from the largest public input and vary delivery and pickup quantities. Each demand is between 10% and 50% of capacity for the current data. Either visit order can therefore fit in an otherwise empty vehicle. Only delivery followed by pickup is allowed when those visits are consecutive. The published checker rejected revision 7 on all six cases in Docker and accepted revision 3 on all six.

The legacy controller runs the first 10-second case before public training and sends any feasibility error to the normal repair step. Synthetic costs do not affect the public ranking. Release preparation and exact ZIP replay require all six cases. These tests cover the observed failure mode. A pass cannot guarantee that every possible output is feasible.

## Human review before any upload

- Use the published Docker images for the final checks. A GPU7 run alone missed a Crew solver crash in testing. Compare the exact ZIP hash against its review manifest and check the public and stress results before using an attempt. Do not bypass a failed check by repacking files or using a direct upload. Keep the local submission receipts because the release check matches solver hashes to previous failures.
- Compare each changed solver with the strongest available previous candidate on the same cases, in the same image and at the same time limit. Review feasibility failures and objective changes separately. For Crew, report costs on the larger generated cases with and without base constraints. A successful feasibility check alone says nothing about improvement over the previous solver.
- Verify the live [terms](https://frontieror-challenge.com/terms), relevant stage, team, remaining quota and deadline. Participants must be at least 16, use one account each and belong to only one team at a time. Keep credentials private. No collusion, extra accounts for quota, scoring manipulation or interference with the portal.
- Inspect the exact source for rights, license compatibility, personal data, secrets, prohibited behavior, attempts to read other instances, remote calls and hardcoded answers. Static checks are incomplete. Reject questionable output and regenerate through the workflow. Do not hand-edit it.
- Check coverage, archive SHA-256 and the selected Python 3.14 image. Review any omissions together. Use the reviewed ZIP unchanged. The upstream starter's direct submit command repacks the working tree and bypasses our verification records.
- Keep authentication and model credentials outside the archive. The official token belongs on the trusted controller only. Use environment variables for model configuration. The population subprocess gets an explicit environment and the starter Docker runner supplies its own container variables.
- [Registration and track selection](https://frontieror-challenge.com/docs) close 27 December 2026 at 23:59 EST. Qualification has four weekly rounds of 10 problems. Submissions open each Monday and close each Friday from 4 to 29 January 2027. Testing scores do not count. Main-track finalists must provide algorithm and framework source. Review the detailed final rules on 1 February 2027 before using this workflow for the 8–14 February final.

## Evidence and limits

The historical pilot passed the two public Orienteering checkers in native runs. Its tuned objectives of 263 and 13,664 trailed the original 287 and 14,322. This is evidence about the excluded pilot only. Existing practice ZIPs remain historical artifacts.

The local suite exercises the real loader, OpenEvolve parent selection, rejection paths, archive construction and mocked model, Docker and account responses. No automatic upload is implemented.

On 18 December 2026 a separate diagnostic on gpu7 used Qwen2.5-Coder 32B on the A100 to generate Python solvers. Docker was unavailable. Each solver ran on the CPU in a fresh CPython 3.14 WebAssembly guest with a 60-second external timeout. The published checker ran separately. The default search failed to produce a feasible seed. A smaller run with an explicit three-city seed instruction, one evolution iteration and up to three repairs passed both training, selection, blind and public cases. All four proposed revisions failed training, so the original generated seed survived. It scored 181 and 200 on the public cases, well below the historical baseline. The checker and independent verifier confirmed both saved solutions again locally.

The competition server completed evaluation of the generated Orienteering solver in the testing stage. This diagnostic produced no Docker verification receipt. Full generation with the published Docker images remains unverified.

The follow-up testing run used one GPT-6.3 Astra response at medium reasoning. Generation and GPU7 evaluation were separated so an interrupted SSH connection could be retried without regenerating the candidate. The harness matched the recorded prompt, tested the unchanged response in Python 3.14 WebAssembly on GPU7, and checked the serialized program again before packaging it. This run used 10-second synthetic cases and the published 60-second limit for each public case. There was no evolutionary iteration in this comparison.

| Public case | Previous generated solver | Astra solver, both replays | Non-depot stops | Travel used | Slower replay |
|---|---:|---:|---:|---:|---:|
| Tiny | 181 | 287 | 6 | 44 of 44 | 0.82 s |
| Large | 200 | 15,528 | 224 | 242 of 242 | 43.61 s |

These are public prize totals. Only the portal can establish the private score. The testing archive has no Docker release receipt.

## Eight-problem testing run

On 18 December 2026 the testing run reused the exact previous Orienteering file. GPT-6.3 Astra generated seven more solvers through the metered controller. It replaced two candidates after a network cost mismatch and a blocked Python attribute. The run used one candidate per problem plus those repairs and skipped OpenEvolve iterations. The framework now gives Astra separate guidance for each testing problem and retains a schema-based prompt for unfamiliar problems.

GPU7 ran the solvers on CPU in isolated Python 3.14 processes with restricted file access, no network, a two-CPU affinity limit and a 4 GB address space limit. The solver packages came from the contest dependency lock. The starter and published checkers accepted all 12 public cases twice. The slowest run took 56.4 seconds of 60. These tests used Linux Landlock and seccomp on GPU7. They do not certify the Docker release workflow.

The controller matched each solver to its saved model response plus the fixed starter loader. It also checked the current problem definitions, public inputs, checkers and environment before submitting one ZIP with all eight solvers. The ignored `runs/testing-eight/` directory holds model records, public reports, the archive and the portal receipt. Keep this directory private.
