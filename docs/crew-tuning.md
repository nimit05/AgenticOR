# Crew search calibration

**Use one initial design, four evolutionary improvements and the top three training leaders plus the baseline for Crew.** The [configuration](../frontieror.toml) applies this only to future Crew searches. The other seven problems retain their settings. The saved revision 6 solver and ZIP are unchanged.

## Where the original numbers came from

Commit `64c2800` introduced two initial solver designs, three evolutionary improvements and a shortlist of three training leaders plus the baseline. The project history contains no benchmark for those defaults. The earlier revision 6 was a single generated improvement, so its benchmark did not measure the effect of any of these settings.

## Development results

Each cell shows the percentage change in geometric mean validation cost from the original two-design, top-three setting. **Lower is better.** The number of evolutionary improvements is five minus the initial design count. Calls include repairs. The same five proposal slots were available to each setting.

| Initial designs | Improvements | Calls | Top 1 | Top 2 | Top 3 | Top 4 | Top 5 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 | 6 | −0.78% | −0.78% | **−4.91%** | −4.43% | −4.43% |
| 2 | 3 | 7 | −1.19% | −0.42% | 0.00% | −0.57% | −0.57% |
| 3 | 2 | 6 | −0.40% | +0.02% | −0.54% | +1.53% | +1.53% |
| 4 | 1 | 6 | +0.33% | +0.08% | +0.04% | +1.53% | +1.53% |
| 5 | 0 | 6 | +0.33% | +0.33% | +0.08% | +1.58% | +1.58% |

The baseline ranked fifth in every training pool. Top 3 therefore tested four unique candidates, and top 4 and top 5 both tested all five. Across the 25 settings, there were 15 distinct sequences of selection winners. All settings produced valid schedules on all six validation pairs.

With one initial design, top 3 beat top 4 on development cost while using 24 candidate evaluations across the six selection sets, compared with 30. Summed solver time fell from 891.8 to 694.7 seconds. This measures selection work. Parallel jobs reduce elapsed time, and model response times are separate.

## Fresh confirmation results

The selected setting lowered geometric mean cost by **6.12%** over the original setting, from 2,439.94 to 2,290.55. It won seven pairs and lost one. The two-sided sign-test probability is 0.0703. The preselected one-sided test for an improvement gives 9/256 = 0.0352. This met the planned 0.05 threshold for the directional test. These probabilities describe new case draws given this pool of programs.

Each row uses an independent selection set followed by the same two validation inputs for both winners. Costs are shown in the order 13,000 rotations with base constraints, then 45,000 with single-leg options.

| Pair | Original costs | New costs | Change in geometric mean |
|---|---:|---:|---:|
| 1 | 2,268 / 2,652 | 2,126 / 2,620 | −3.77% |
| 2 | 2,191 / 2,800 | 2,006 / 2,309 | −13.11% |
| 3 | 2,254 / 2,680 | 2,124 / 2,404 | −8.06% |
| 4 | 2,158 / 2,743 | 2,071 / 2,436 | −7.68% |
| 5 | 2,199 / 2,797 | 2,179 / 2,526 | −5.40% |
| 6 | 2,173 / 2,444 | 2,040 / 2,361 | −4.77% |
| 7 | 2,447 / 2,552 | 2,223 / 2,338 | −8.77% |
| 8 | 2,214 / 2,648 | 2,290 / 2,738 | +3.42% |

Both settings retained four candidates in every confirmation set. The new setting selected the same evolved program on six of the eight sets. Its presence matters to the result. The confirmation compared two search configurations with a shared pool of generated programs. It did not test revision 6 against a new contest submission.

All 276 development checks, 176 confirmation checks and 27 separate regression checks passed on GPU7. The six distinct candidates shortlisted for confirmation passed all 18 of their tests on the three known crash cases. These are CPU diagnostics under the isolated GPU7 runner. The normal Docker release checks still apply.

## Experiment design

- **Generation.** One shared set of GPT-6.3 Astra proposals used the regular Crew prompt, a common training set and OpenEvolve parent selection. Identical requests at the same draw index shared a response across configurations. Repeated requests within a search used fresh draws. Ten different programs passed training. Three other responses needed repairs. Two requests that produced no usable response were retried separately and excluded from the calls column.
- **Selection.** Each setting was replayed on six independently generated selection sets. Each set contained three 15-second cases with 5,000, 42,000 and 44,311 rotations. The first feasible program was always included exactly once. All configurations reused the same measured results when the executable and input were identical.
- **Validation.** The selection winner faced two fresh 60-second cases per set. One used 184 legs and 13,000 rotations with four base constraints. The other used 228 legs, 45,000 rotations and single-leg options. The published checker and independent checks verified the outputs on GPU7. The regular blind split was excluded. A failed block disqualified a setting. Among complete settings, lower geometric mean cost won, followed by fewer selection evaluations and fewer model calls.
- **Confirmation.** The one-design, top-three challenger was frozen before drawing eight more paired sets. Only that setting and the original comparator were evaluated. The unit for the one-sided sign test was one pair of costs per set. Ties were excluded. The planned threshold for a cost improvement was a lower overall geometric mean and a one-sided probability at most 0.05, with no failed blocks.

The case generators used training seed 7149032638. For block `b`, selection used seed `7149032638 + b` and the two validation cases used seeds `8169032600 + 2*b` and `8169032601 + 2*b`. Blocks 0–5 were used for development and 6–13 for confirmation. See [offline replay instructions](../README.md#compare-search-settings).

This comparison tests selection on fresh inputs for a single shared generation pool. It cannot establish how often a new model run will generate equally strong candidates. During this experiment, losing every initial design stopped the search. The [subsequent harness evaluation](harness-evaluation.md) led to a shared recovery rule that uses remaining slots for new designs until a parent is available. Costs here describe synthetic Crew instances. They cannot predict private scores or justify changing the other problems.
