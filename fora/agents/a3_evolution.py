"""A3 - algorithm evolution with OpenEvolve (architecture section 6). Owner: SEARCH agent.

Improves the feasible solutions the frozen baseline finds within the time limit. Its own population,
prompts, allowed changes (the solver's EVOLVE-BLOCKs only), budget, seeds and checkpoints. Explores by
level: parameters first (sensitivity), then components (path generation, repair rules, move selection,
warm starts), then overall strategy when the earlier levels plateau. The mathematical specification,
tests, objective recomputation and selection rules stay outside the editable space.
Runs OpenEvolve in the Python 3.12 environment (fora.evolve_worker); every model call goes through
fora.llm.chat and is recorded.
"""

from pathlib import Path

from fora.types import Candidate, Case, Context, Formulation, Problem


def evolve(problem: Problem, baseline: Candidate, formulation: Formulation, train: list[Case],
           references: dict[str, float], ctx: Context, *, out_dir: Path, iterations: int,
           top: int = 3) -> list[Candidate]:
    """Fitness = mean official score on `train` (public + TRAIN cases) against the fixed `references`
    (the baseline's objectives), a failure scores 0; checker messages return to the model as artifacts.
    Early stop after settings.budget["patience"] children without a gain above settings.budget["threshold"].
    Returns up to `top` distinct candidates better than the baseline on training (origin "A3",
    parent baseline.id, metrics with training quality/time share), best first. Never returns code that
    failed fora.safety.check. Charges ctx.budget for every model call ("a3")."""
    raise NotImplementedError
