"""Coordinator (architecture sections 1, 2, 7, 8): schedules the agents, manages retries and budgets,
preserves the best verified solver (the incumbent) and records every decision. Owner: COORD agent.

Run as `starter/.venv/bin/python -m fora.coordinator <slug> --phase baseline|improve [--run-id ID]`.
State persists in runs/<slug>/<run id>/state.json between phases.

Baseline phase (secure a verified baseline for as many problems as possible first):
  1. In parallel: A1 formulates (consulting memory); A5 prepares its independent kit.
  2. C0: A5 reviews the formulation; REVISE -> A1 revises (<= budget formulation_revisions).
  3. A2 builds the first runnable candidate for the top-ranked method.
  4. C1: run the first public case + A5's tiny cases; A5's first-run report goes to both A1 and A2.
     Model defect -> A1 revises, then A2 rebuilds; code defect -> A2 repairs; both -> model first.
  5. C2: all public, tiny, regression and stress cases, time and memory. PASS -> freeze the baseline as
     the incumbent. Disclosed stress failures become regression tests and are replaced (a5.disclose).
     The same failure repeated (same_failure_limit) -> back to the reviewed model or the next method.
  6. C5 release of the baseline (algorithms/<slug>/solve.py), so a verified solver exists early.
Improve phase:
  7. Synthetic TRAIN and VALIDATION cases (fora.instances, coordinator's context). Fixed references =
     the frozen baseline's objectives.
  8. A3 and A4 start separate searches from the same frozen baseline, in parallel (A4 only if applicable;
     else its budget goes to A3). A4's best module is certified; A5 reviews each family's argument.
  9. Four-way comparison on identical cases, seeds and limits, from a clean state: B, H, C, HC (A2
     checks compatibility; incompatible combinations are skipped with the reason).
 10. Choose: correctness first (unresolved failures, invalid cuts, missing outputs, failed public cases
     excluded), then quality vs the fixed references, reliability (timeouts, peak memory, worst
     regressions; failures counted), full deadline; A5 reviews suspicious gains and the proposed winner
     (C3/C4). A rejected candidate never overwrites the incumbent. Record why.
 11. C5 release: clean rerun of the exact package (Docker replay of the public cases, native held-out
     cases, dependency check). Failure -> revert to the last verified version.
Stopping: deadline near -> stop generating and verify the incumbent; no baseline -> record unresolved.
"""

from fora.types import Context, Problem


def baseline_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 1-6. Returns the state dict (also saved)."""
    raise NotImplementedError


def improve_phase(problem: Problem, ctx: Context) -> dict:
    """Steps 7-11, from the saved state of the baseline phase. Returns the state dict."""
    raise NotImplementedError


def release(problem: Problem, ctx: Context, state: dict) -> dict:
    """C5 for the incumbent; on success write algorithms/<slug>/solve.py and runs/.../release/."""
    raise NotImplementedError


def main(argv=None) -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
