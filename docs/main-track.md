# AgenticOR — FrontierOR Main track

Reviewed against the published rules on **18 December 2026**. This page supersedes the earlier architecture sketches. It describes our qualification workflow. Only the organizers can decide eligibility. The full model-to-Docker run is still pending.

![A model writes complete solvers, the starter checks them in Docker, and the team reviews a local round archive](main-track.svg)

[High-resolution diagram](main-track.png) · [Setup and commands](../README.md)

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

1. **Generate.** The official starter dispatches one job per problem. The default prompt includes the statement, schemas, optimization direction, constraints and time classes. Orienteering uses a shorter prompt with the input schema, route constraints, objective and output fields. Two initial attempts use different instructions. A repair retains the design goal and adds failure details. The default configuration allows at most ten model calls per problem, including the three subsequent search iterations and their repairs.
2. **Evaluate.** The starter runs the solver and published checker in separate Docker containers. The official environment uses x86-64, 2 vCPUs, 4 GB with no swap, no network, 256 processes and threads, 1,024 open files, read-only inputs and algorithm files, 1 GB for work and 64 MB for temporary files. Only the output directory and temporary space are writable. Time classes are 10, 60 and 300 seconds. Local Docker is an approximation. We conservatively count the measured wall time including container startup. Stop if Docker, the image or checker is unavailable.
3. **Evolve.** The first feasible model program is the baseline. The Python 3.12 [OpenEvolve adapter](../population.py) reconstructs the population from successful source strings and training scores and samples a parent by island. The model proposes the entire replacement program. Automated changes may affect parameters alone. The terms do not expressly settle whether tuning a predefined solver suffices. Our pilot is excluded from generation, fallback and release. Neither a particular optimizer nor multiple agents are compulsory.
4. **Select.** Compare candidates on identical cases. The default score uses signed, direction-aware objective ratios against the first feasible program, capped at two. Orienteering uses the mean fraction of available prize collected so that strong programs can be distinguished even when the first feasible program is weak. In both cases lower mean runtime share breaks ties. Orienteering and airline crew scheduling have separate synthetic holdouts. The other problems use public development cases and the published checker.
5. **Verify.** Test the frozen solver on every public case with the official loader. Save only matching bytes. Keep prompts, replies, parent hashes, settings, case seed, checks and verification receipts under ignored `runs/`. Preserve the framework source and environment pins separately. The receipts detect accidental drift. They cannot prove authorship against someone rewriting the entire record.
6. **Prepare locally.** Refresh public data in a temporary project. Compare statement, schemas, checker files, cases, time limits, image metadata and saved source against the recorded run. Reconstruct the exact file from the accepted model response and loader. Retest those bytes in Docker before building the archive. Produce a separate review manifest. No code in this release command sends a submission.

## Orienteering search

The [Orienteering workflow](../orienteering.py) asks the model to keep an affordable triangle as a fallback and build variable-length routes. The compact prompts try greedy walks with different tradeoffs between prize and distance. For GPT-6.3 Astra the harness defaults to medium reasoning and gives the model room for iterated local search, route perturbations and exchanges. All executable algorithm code comes from model responses.

Each search generates fresh small Euclidean cases and larger cases with shortest-path distances on random weighted graphs. The job record contains the seed. The published checker and an independent verifier check route validity, travel and prize.

| Phase | Cities | Decision |
|---|---|---|
| Training | 25 and 150 | Send the model prize, stops, travel, budget and timing. Request a repair if a two-stop route leaves a profitable insertion within budget. |
| Selection | 32 and 450 | Test the first accepted seed and up to three training leaders. Record failures separately. Freeze the highest-ranked survivor or stop if all fail. |
| Blind evaluation | 60 and 500 | Test the frozen winner once. A failure stops promotion. |
| Public replay | All downloaded public instances | Check the same solver against the published inputs. Only the Docker workflow can issue a release receipt. |

Selection and blind results stay out of model prompts. The local fraction of prize is useful for comparing candidates on the same cases. A competition score uses a separate reference objective.

## Airline crew scheduling

The public case has 25 candidate rotations. It cannot exercise the cost of a large optimization model. The [crew test generator](../crew.py) builds additional instances from a recorded random seed, including cases with fractional base utilization bounds and cases without single-leg rotations. Each instance contains a feasible partition. The generator shuffles the columns and keeps the witness out of the solver input.

| Phase | Synthetic rotations | Local limit per case |
|---|---:|---:|
| Training, alongside the public case | 2,200 and 3,200 | 10 s |
| Selection | 5,000 and 42,000 | 15 s |
| Blind evaluation | 9,000 and 50,000 | 60 s |

The published checker verifies coverage, base constraints and objective. The harness also checks that the selected rotation IDs agree with the binary variable values. Only training results go into a revision prompt. The final public replay still uses the original public time limit. Synthetic results measure performance on these generated inputs and cannot establish a private score.

## Human review before any upload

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
