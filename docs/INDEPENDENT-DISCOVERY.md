# Independent discovery in a combined run

The team must derive a solver from the problem definition, public research and experiments. A prior submission
can remain the best release even when a fresh implementation falls short. The round reports those outcomes
separately. The default now uses [previous experimental findings](REPEAT-RUNS.md) while writing fresh code.
Use `--set combined.continuity=false` with the default `combined.independent=true` for a blind comparison.

## What the December 24 run established

Run `20261224-205129` covered eight problems. No new eligible release was produced. Three problems reached a
verified baseline. Barnhart and Fischetti adopted their pins and StockSim repaired a registry solver. The other
five never reached C2 approval. This gives **zero independently constructed, verified baselines** in that run.

| Problem | Working baseline | Abstracts available / listed works |
| --- | --- | ---: |
| Barnhart | Adopted | 6 / 10 |
| Bodur | None | 8 / 14 |
| Cordeau | None | 8 / 13 |
| Fischetti | Adopted | 3 / 16 |
| Hoffman | None | 6 / 14 |
| Nagy | None | 5 / 15 |
| StockSim | Repaired registry solver | 9 / 15 |
| Wang | None | 4 / 14 |

All eight academic dossiers were reused. Of 111 listed works, 40 contributions cited an abstract as the basis,
59 relied on model knowledge and 12 on titles. A verified bibliographic record established that the paper existed.
It provided no guarantee that the proposed method applied to this variant.

### Why counting Wang examples gave a misleading signal

The two archived Wang solvers each passed 11 of 15 development checks. The team started by repairing a different,
suspended solver that passed 12. The first seed was measured at 21:18 and the first fresh method started at 22:16.
Fifteen of the sixteen C1 attempts passed 13 checks. The same two blocking failures persisted across all sixteen.
The checker reported passengers still waiting at the last departure deadline. That suggests a design question
about preserving feasible future service as vehicle time is committed. A transferable experiment would vary
route overlap, demand concentration, fleet slack and input order independently, then check feasibility, objective
quality and runtime against a construction without the proposed recovery step.

The following scores come from **one local fallback ranking**. SHA-256 of each archived Wang `solve.py` matched
the measured bytes. The December 22 package has since been invalidated. The archived files serve as evidence only.

| Measured bytes | SHA-256 prefix | Ordinary V | Adversarial A | Combined Q |
| --- | --- | ---: | ---: | ---: |
| Dec 20 baseline and rerun | dee3511175bd | 1.228917 | 1.312886 | 1.254108 |
| Dec 22 paired | b4987960c8bd | 1.410578 | 1.158320 | 1.334901 |
| Dec 24 team fallback | b0aa846105ed | 1.409776 | 1.343168 | 1.389793 |

The team fallback gained on the adversarial set and trailed the December 22 solver slightly on ordinary
validation. Two unresolved blockers kept it from qualifying. These numbers cannot establish independent
reproduction or performance on the private challenge distribution.

To audit locally, read `runs/<slug>/20261224-205129/team/state.json` for the baseline and its parent,
`team/log.txt` and `team/failure-history.json` for the checks, and `team/literature/dossier.json` for evidence.
For Wang, match `feasibility_lines[0].seed.ranking` in the team state and the last decision's `scores` in
`final/state.json` to the digests in `../AgenticOR-five/submissions/*/algorithms/wang2019_lmts/solve.py`.
The ordinary comparison and fallback ranking can have different denominators. Never mix their scores.

## How discovery works now

1. **A1 researches the problem.** The paper stage looks for missing abstracts of verified works and records the
   source. A separate implementation reviewer plans a problem-family search and a related algorithm search,
   then examines small code excerpts alongside available abstracts. It proposes a mechanism, adaptation, risk
   and a test that could disprove the idea. A1 explains which mechanisms to use or reject. Two proposals feed
   a single reviewed formulation.
2. **A2 derives a solver.** A fresh build receives the statement, public structure, formulation, research and
   summaries of this run's failure patterns and the frozen prior findings when enabled. It receives no registry
   program, raw prior failure records or list of generated gate examples. The full gate still runs. Repair prompts use the checker evidence to diagnose
   constraints and omit the planted objective target. A failed design gives preference to a new method family.
3. **Repeated failures reopen the design.** Once two designs share a blocking failure, A1 can use the dossier
   and current symptoms to propose a new method once within the existing budgets. The revised formulation
   goes through C0. If no useful revision is available, normal repair and method switching continue. Only this
   run's candidates may seed recovery.
4. **A3 and A4 work on the same accepted solver.** Both receive the research findings. A5 stays isolated from
   the dossier. Existing feasibility checks, adversarial testing, final comparison and release review still apply.
5. **The round reports discovery separately.** The `discovery` field records `informed`, `prior_runs`, the baseline, nominee count, best
   measured nominee, strongest measured historical reference and score differences. Both sides must be free
   of blockers and fully measured in the same final head-to-head comparison. A missing comparison remains
   unknown. A fallback or retained historical solver cannot generate discovery credit.

## Scope and controls

- The default for `--combined` is `combined.independent=true`. Set `combined.independent=false` for a deliberate
  inheritance experiment. It has a distinct experiment id. Existing runs retain their original evidence.
- `combined.implementation_review=true` enables the literature child. It uses up to two existing literature calls.
  `run.literature=false` disables the whole research stage. An academic cache hit still gets one child review
  per new run. A resume reuses that run's completed report. The academic cache expires after
  `literature.cache_days` and is versioned separately from implementation findings.
- The reviewer sends generic search terms to the [public GitHub API](https://docs.github.com/en/rest/search/search#search-repositories).
  It reads a bounded sample from repositories with selected permissive license metadata. It never clones or
  runs the code. The research model sees excerpts. Authors see brief design hypotheses. A line match locates
  evidence but cannot prove correctness, licensing or transferability. An unavailable service, empty result,
  unsupported finding or insufficient budget is recorded in `team/literature/implementations.json`.
- Review `team/literature/dossier.md` for commit links, `team/state.json` for any strategy reconsideration and
  the round summary for matched scores. Use a new run id. The offline rehearsals below check the launch,
  assignments and budget. Measuring quality requires actual model-generated solvers on fresh held-out suites.

```sh
starter/.venv/bin/python -m fora.preflight --combined
starter/.venv/bin/python -m fora.preflight --combined --cold
```

A convincing result requires repeated independent starts, fresh unseen evaluation cases, matched time and compute,
and an unchanged historical control. Count failures and missing baselines over **all** problems. Review ordinary
and adversarial scores separately. Promotion requires a reproducible gain with zero regression on scored cases. The
[challenge guidance](https://frontieror-challenge.com/getting-started) explains how public development examples
relate to private evaluation.
