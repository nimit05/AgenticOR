# Protecting good solvers

## Default registry

All eight problems use `../registry-protected`, resolved relative to the worktree. The initial incumbents
come from `fast-20261227`. StockSim keeps the promoted `6b1974e6b93f` as incumbent and the earlier
`f3246e824cc7` as an eligible protected version. Both are protected. The old shared `../registry`
and smaller job's `state/fast-20261227/registry` remain separate.

Setup initializes this directory once. Existing default registries keep their later decisions,
including public suspensions. `FORA_REGISTRY` or `[registry] path` can select a different registry.

- With the smaller job available, initialize a new shared directory using
  `starter/.venv/bin/python -m fora.champions --init-default --from state/fast-20261227/registry`.
  This copies the full registry, checks the stored bytes and regression seals, and preserves eligibility.
- On a clean checkout, `./setup.sh` uses `fora.champions --init-default`. It reconstructs the protected
  solver set from the versioned [manifest](../benchmarks/protected/manifest.json) and exact solver files.
  Each entry uses its original specification, checker and environment key. Local run history,
  regression inputs, previous approvals and supporting evidence stay in the full local registry.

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
