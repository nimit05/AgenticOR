# Can local scoring identify the best submitted solver?

**Update** — The [fresh confirmation with A5 input checks](GENERATOR-QUALITY.md) passed with **31 of 43** right,
3 tied and 9 wrong. This page preserves the earlier experiments and their original recommendations.

The earlier medium confirmation got **20 of 43** comparisons right. It needed **28**.
The highest local scores identified only portal winners on three of eight problems. The first draw did the same,
with Nagy in place of StockSim. Neither result establishes that replacing a champion will help on private instances.

## December 26–27 replay

The experiment used the same 34 submitted programs in both draws. The second used fresh seeds and medium size
settings with the same generators. The recorded portal scores are supplied observations. The replay cannot verify
the private instances, leaderboard readings or evaluation dates.

The predeclared rule in `state/scoring-20261226/confirm.py` requires at least 65% of **all** comparable pairs.
Within a problem, portal scores at least 0.0004 apart make a pair. A local difference of at most 0.0002 is a tie.
A tie contributes to the denominator and earns no credit. One observation per program per case tests the matched
mean. A real release also requires repeat measurements, improvement on V and Q, feasibility and review.

| Draw | Inputs used / drawn | Solver observations used / recorded | Right | Tied | Wrong |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed sizes, diagnostic | 106 / 107 | 450 / 454 | 18 | 6 | 19 |
| Medium confirmation | 94 / 94 | 400 / 400 | 20 | 13 | 10 |

The first comparison script assigned zero for four checker timeouts on the same Cordeau input. The checker hit
120 seconds on every program. Removing that input for **all four** leaves the pair counts unchanged. This exclusion
is diagnostic only. An unmeasured observation prevents a confirmation pass. In the medium draw, the checker rejected
both witnesses from one Nagy adversarial generator before the solvers ran. Nagy therefore had ten cases.

Of the 19 initially wrong pairs, seven became right, four tied and eight stayed wrong. Of the 18 initially right
pairs, three tied and two flipped to wrong. All six original ties persisted. The net gain was two correct rankings.
The changed seeds and mix of cases prevent attributing that change to size alone.

## Which solver would the score favor?

Each triplet gives **right / tied / wrong**. A distinguishing input separates at least two local scores by more
than 0.0002. The top group contains every solver within 0.0002 of the largest local matched mean. “Best” means every
member shares the highest portal score, “mixed” includes both best and weaker versions, and “miss” excludes every
portal winner. These are diagnostics of the ranking before any release checks.

| Problem | Mixed sizes | Medium | Medium distinguishing inputs | Medium top group |
| --- | ---: | ---: | ---: | --- |
| Barnhart | 1 / 2 / 2 | 0 / 3 / 2 | 2 / 12 | Mixed |
| Bodur | 0 / 1 / 1 | 0 / 2 / 0 | 5 / 12 | Mixed |
| Cordeau | 3 / 0 / 0 | 3 / 0 / 0 | 12 / 12 | Best |
| Fischetti | 2 / 0 / 2 | 4 / 0 / 0 | 10 / 12 | Best |
| Hoffman | 1 / 3 / 3 | 0 / 7 / 0 | 0 / 12 | Mixed |
| Nagy | 3 / 0 / 2 | 2 / 0 / 3 | 10 / 10 | Miss |
| StockSim | 8 / 0 / 7 | 11 / 1 / 3 | 12 / 12 | Best |
| Wang | 0 / 0 / 2 | 0 / 0 / 2 | 9 / 12 | Miss |

StockSim contributes 15 of the 43 pairs and 11 of the 20 correct comparisons. The remaining seven problems
contribute 9 correct out of 28. Pairs sharing the same solvers are dependent. The 43 comparisons are useful as
a fixed benchmark, with limited evidence for generalizing to new problems.

### Why reweighting alone has little room

On **14 of 43** medium pairs the higher portal scorer never scored higher on even one local input.
Those pairs come from Hoffman (7), Barnhart (5), Nagy (1) and Wang (1). A nonnegative weighted mean of the
same case differences cannot exceed the largest difference. Even choosing weights separately per problem could
therefore get at most **29 of 43** right at this tolerance. This bound does not imply that 29 can be achieved.

- **Wang** favored 24 December locally (0.98860), ahead of 19 December (0.98570) and 20 December (0.88144).
  The 20 December solver led on the portal at 0.9579. It left passengers unserved on one medium adversarial input.
  The two reversed pairs persist on ordinary cases alone and in each generator's separate medium results.
- **Hoffman** produced identical objectives from five programs on all 12 inputs. The selected rotations differed
  on eight inputs. Merely generating different feasible assignments does not guarantee meaningful cost tradeoffs.
- **Barnhart** had ten medium inputs with no separation. On the eight ordinary inputs, several generated networks
  gave very few commodities a second capacity-feasible path, even before other commodities competed for capacity.
- **Nagy** separated the solvers on every input but favored the lowest portal scorer. Six of the ten medium inputs
  used 199 customers, the size of the large public example. A size knob alone tells us little about the distribution.

## What to change before another confirmation

1. Give A5 independent, problem-specific checks of the generated **inputs**. For Hoffman, verify interacting
   alternatives with different feasible costs. For Barnhart, count viable alternative paths and shared bottlenecks.
   For Wang, vary passenger arrival bursts, fleet reuse before the deadline and route overlap together. For Nagy,
   check realized customer counts, clustering and pickup versus delivery loads, and fix rejected witnesses.
2. Validate generator quality on a development draw using a few different algorithm families, with portal scores
   withheld. Record realized sizes, feasibility and the fraction of inputs that separate solvers. Fix a flat
   generator before spending a full panel on it. Retire the development inputs. Keep every valid case from the
   independent confirmation, including ties and losses.
3. Freeze generators, case counts, seeds, limits, solver hashes and the 28/43 rule before the next confirmation.
   Capture full solver, input and checker hashes at execution. Use the same equal-input matched mean. Report the
   top group per problem alongside the pair count and flag any proposed replacement of a protected solver.
   Repeated use of these 34 programs warrants a later check on previously unseen submissions.

## Reproduce locally

From this worktree with the original private archive and its recorded paths available, run

```sh
starter/.venv/bin/python -B -m fora.panel_audit state/scoring-20261226
starter/.venv/bin/python -B -m fora.panel_audit state/scoring-20261226 --json
```

Exit code 1 is the expected failed confirmation. Code 2 means missing, changed or incomplete evidence. The audit
uses production case scoring and matched means. It never runs solvers, calls a model, selects a release or writes
to a registry. The [replay manifest](../benchmarks/scoring-20261226.json) pins the supplied labels by digest,
the solver identities and each problem's case lists, inputs, witnesses and result files. Judged outputs are
checked against the saved lengths and hashes. The archive uses 12-character solver prefixes. Each resolved
uniquely against the available submissions, algorithms, registry records and champions. The manifest was made
during this review. It cannot retroactively attest to the bytes executed in the original runs.

All eight [champions](../benchmarks/champions/) match a best provided portal score. All eight were protected
incumbents in `state/scoring-20261226/registry` at review time. The default sibling `../registry` had none of these
protections. Keep the archive read-only. For a future pilot, follow [champion setup](PROTECTION.md) and set
`FORA_REGISTRY` to the prepared copy **before** [pilot preparation](PILOT.md). The pilot snapshots that registry.

The offline combined rehearsal on a temporary copy verified a local package containing all eight champions.
It loaded previous runs on all eight problems, while the ten cold-start problems had no history. The rehearsal
checks setup and preserves independent solver development. It provides no new evidence about ranking quality.
