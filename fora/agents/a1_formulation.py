"""A1 - literature reviewer and formulation author (architecture sections 1, 3). Owner: A1A2 agent.

Interprets the problem, compares published approaches (slug hints the source paper, e.g. smith1999 ->
"Smith 1999"; follow the challenge definition when the paper differs and record the difference), answers
the four questions per method, and writes the initial mathematical model with an identifier for every
hard requirement. Consults research memory at the start of a new problem. Owns the original formulation.
"""

from fora.types import Context, Formulation, Problem, Review


def formulate(problem: Problem, ctx: Context) -> Formulation:
    """Literature search (fora.literature, if ctx.settings.run["literature"]) + model knowledge +
    ctx.memory.digest(...) -> Formulation v1 (author "A1"): requirements R1.., sets, parameters, variables
    with domains, objective, constraints tagged with requirement ids, output reconstruction, model_kind,
    a ranked method portfolio (a fast constructive method, a mathematical-programming baseline and a
    specialized improvement method when the problem supports them; rank 1 = can give A2 a feasible
    solution early), known valid inequality families, variant differences, literature list.
    Saves a1/formulation-v1.json and a1/literature.json; stores literature/mathematics records in memory."""
    raise NotImplementedError


def revise(problem: Problem, formulation: Formulation, review: Review, ctx: Context) -> Formulation:
    """Answer A5's findings owned by A1: correct the model (or show exactly which equation enforces the
    requirement). Returns version + 1, keeps requirement ids stable. Saves a1/formulation-v<n>.json."""
    raise NotImplementedError


def next_method(formulation: Formulation, tried: list[str]):
    """The best-ranked Method not in `tried` (names), or None. Used by the stopping rules."""
    raise NotImplementedError
