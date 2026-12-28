# Protecting good solvers

## Default registry

The default registry is `../registry-protected`, relative to the checkout. The tracked
[manifest](../benchmarks/protected/manifest.json) pins the exact bytes, specification, checker and environment.
The portfolio uses submission 9 for Barnhart, StockSim and Wang, and submission 7 for Nagy.
Bodur, Cordeau, Fischetti and Hoffman were identical in both submissions.

| Problem | Protected control | Previous protected versions |
| --- | --- | --- |
| Barnhart | `594bf264fd69` | `2791bcb348df` |
| StockSim | `6c995f07fe0c` | `6b1974e6b93f`, `f3246e824cc7` |
| Wang | `f64194732deb` | `3a4e7d033c9d`, `dee3511175bd` |
| Nagy | `b4572ff9f61f` | unchanged |

StockSim's [working copy](../benchmarks/protected/stocksim2026/working.py) measures the process clock
from module startup. The original submission has a swallowed undefined-name error in that calculation.
Standalone A3 measures the corrected copy separately when the corresponding original is the incumbent.
The corrected file has no portal score, protection or release rights.

`./setup.sh` creates a missing registry once. Repeated setup preserves local decisions and suspensions.
A clean install uses the tracked solver files. The local registry additionally holds previous approvals,
regression inputs and evidence. To initialize from an identical protected snapshot, pass
`--init-default --from PATH` to `fora.champions`.

To explicitly upgrade an existing shared default from the earlier portfolio, run
`starter/.venv/bin/python -m fora.champions --update-default`. The command checks all eight keys
before applying the changes, preserves old controls and refuses conflicting incumbents or a suspended target.
It never targets a custom registry. Rerunning it on this portfolio makes no changes.

## Promotion rules

The run of 24 December released nothing, although solvers that score about 1.0 on the portal were already known. They
had failed cases our own generators made to defeat a solver, so they were suspended or passed over. Generated cases are
there to help build a solver, not to be the target. In a combined run:

- **Extreme cases advise.** `[combined] extremes = "advisory"` (default). A stress case, an adversarial validation case,
  an A6 defeat, or a regression case disclosed from an adversarial suite (`fora.feasibility.extreme`) is still run and
  shown to the authors. The adversarial validation cases still count in Q and in the matched mean. A failure on an
  extreme case never blocks, suspends or vetoes by itself. Public, tiny and ordinary cases, a typical final case and a
  reviewer's reproduced counterexample still block. `"block"` restores the old rule.
- **Champions.** The optional `python -m fora.champions COPY` creates an experimental copy using the earlier
  `benchmarks/champions/<slug>/solve.py` selection. It resets StockSim to the earlier champion in that copy.
  A new solver must beat the
  champion in the matched comparison. Only a failure on a public case suspends a champion. A champion that is beaten
  stays eligible. The operator picks the champions outside every run, and no portal score enters the registry or a prompt.
- **Small losses are noise.** `[combined] drop_tolerance = 0.01`: a loss up to this on one ordinary case, or up to the
  spread either solver shows between its own repeats, is no regression. The mean must still improve beyond the noise.
- **A valid plan of doing nothing passes.** Empty decisions the published checker accepts, with an objective at least as
  good as the witness's, are an answer. Empty decisions with only a claimed objective are still a failure.
- **Objections are demonstrated.** A change review (CR) that refuses a program must give an input on which it fails. The
  framework runs that input: a failure blocks and becomes a regression case, anything else is recorded beside a PASS
  (`evidence.objection`). C1 to C4 already worked this way for REVISE and now do for a HOLD.

Not changed: the final release approval (C5A) still holds a release on the reviewer's word. The champion then stays.
