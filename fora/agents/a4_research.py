"""A4 - OR researcher: a separate OpenEvolve search for cuts, separation strategies and other
mathematical improvements (architecture section 6). Owner: SEARCH agent.

Starts from established valid inequality families (Formulation.cut_families) and evolves how to find
violated members: which constraints to inspect, how to form candidate sets, which violated cuts to add,
when to stop separating. Validity is kept separate from performance: a FIXED validator (cut_validator.py)
checks every cut against known feasible solutions and, on small instances, certifies
v* = max_{x in X} (a.x - b) <= 0 with an exact MIP over the solver's exported model; a positive violation
is a witness that refutes the family on that instance. A family enters the verified solver only if it was
never refuted AND (A5 accepted its proof OR it was certified on every checked instance); otherwise it is a
research hypothesis and stays out. If the baseline has no useful relaxation (not MIP-based / no model
export), A4 is not applicable and the coordinator gives its budget to A3.
"""

from pathlib import Path

from fora.types import Candidate, Case, Context, Formulation, Problem, Strengthening


def applicable(baseline: Candidate) -> bool:
    """MIP-based, exports its model (VARIABLES, export_model, to_variables) and calls separate()."""
    raise NotImplementedError


def seed_module(problem: Problem, formulation: Formulation, baseline: Candidate, ctx: Context) -> Strengthening | None:
    """The first separate() module implementing the formulation's known families, with a validity
    argument per family; must pass the validator on known solutions. None if no family survives."""
    raise NotImplementedError


def research(problem: Problem, formulation: Formulation, baseline: Candidate, train: list[Case],
             references: dict[str, float], known: dict[str, list[str]], ctx: Context, *, out_dir: Path,
             iterations: int, top: int = 2) -> list[Strengthening]:
    """OpenEvolve over the strengthening module (its EVOLVE-BLOCKs) with the baseline solver fixed.
    Fitness: 0 if the validator finds a violated known solution (the witness is returned as an artifact);
    otherwise the mean official score of compose(baseline.solver, module) on `train` against `references`,
    with proxy measures (bound improvement per second, violated cuts per round, separation time) as extra
    metrics. `known` = {case name: [checker-accepted solution paths]}. Returns the best modules (metrics
    filled, admission empty), best first. Charges ctx.budget ("a4")."""
    raise NotImplementedError


def certify(problem: Problem, baseline: Candidate, module: Strengthening, cases: list[Case],
            known: dict[str, list[str]], ctx: Context) -> Strengthening:
    """Run the fixed validator per family on `cases` (small instances): refuted (witness saved) /
    certified (exact max violation <= 0 on every checked instance) / open. Fills module.admission
    (family -> {"status", "instances", "witness"?}). A5's proof review is done by the coordinator and
    may upgrade "open" to "proved"."""
    raise NotImplementedError
