# Protecting good solvers

The run of 24 December released nothing, although solvers that score about 1.0 on the portal were already known. They
had failed cases our own generators made to defeat a solver, so they were suspended or passed over. Generated cases are
there to help build a solver, not to be the target. In a combined run:

- **Extreme cases advise.** `[combined] extremes = "advisory"` (default). A stress case, an adversarial validation case,
  an A6 defeat, or a regression case disclosed from an adversarial suite (`fora.feasibility.extreme`) is still run and
  shown to the authors. The adversarial validation cases still count in Q and in the matched mean. A failure on an
  extreme case never blocks, suspends or vetoes by itself. Public, tiny and ordinary cases, a typical final case and a
  reviewer's reproduced counterexample still block. `"block"` restores the old rule.
- **Champions.** `python -m fora.champions COPY` copies the registry and makes each `benchmarks/champions/<slug>/solve.py`
  the incumbent there (`fora.registry.protect`). Start runs with `FORA_REGISTRY=COPY`. A new solver must beat the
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
