"""Lagrangian relaxation and recovery (implementation plan task 12): the offline bound checker, the reference price
loop and the A4 decomposition proposal. Standard library only: imported by the framework (Python 3.14) and importable
by the OpenEvolve workers' interpreter (Python 3.12). Generic: no problem or benchmark name appears here.

The framework never writes solver code: a relaxation reaches a solver only as A4's reviewed PROPOSAL (below), which
A2 integrates into the generated body through a recorded reply. This module holds the mathematics the framework itself
uses to check such a proposal on tiny cases, and the proposal's schema.

1. Sign conventions (`normalize`). A declared relaxation is a model in the shape of the MIP contract's export_model
   (CONTRACTS.md: {"sense", "objective", "constant", "variables": {name: [lb, ub, type]}, "constraints": [[coefs, lo,
   hi], ...]}) plus the indices of the RELAXED rows (the coupling constraints). Every other row and every variable
   domain stays in the retained feasible set X. The checker always works in minimization form: a maximization
   objective is negated (sign = -1), and every value it reports is converted back to the original sense.
       a row  a.x <= hi  becomes  g(x) = a.x - hi <= 0        multiplier lambda >= 0
       a row  a.x >= lo  becomes  g(x) = lo - a.x <= 0        multiplier lambda >= 0
       a row  a.x == b   becomes  h(x) = a.x - b = 0          multiplier mu free (either sign)
   A relaxed row with two different finite sides is ambiguous: declare it as two rows.
       L(x, lambda, mu) = sign * f(x) + lambda . g(x) + mu . h(x)
       d(lambda, mu)    = min over x in X of L(x, lambda, mu)
   For minimization d is a LOWER bound on the optimum for every lambda >= 0 and any mu (weak duality); for
   maximization -d is an UPPER bound. Prices are one number per relaxed row index ({row index: value}).

2. Exact evaluation (`dual`, `optimum`). X is split into independent blocks (connected components of the retained
   rows); d is the sum over blocks of the exact minimum of the block's priced objective, found by enumerating the
   block's finite domain, plus the constants (the objective constant and -sum of price x right-hand side). The
   optimum enumerates the product of the blocks' feasible points against every row. Integer domains must be finite;
   a continuous variable is accepted only when fixed (lb == ub). Beyond MAX_BLOCK_POINTS / MAX_POINTS enumeration
   stops with TooLarge: the check is then "unchecked", never "valid".

3. Bound validity (`check`). For minimization the checker verifies  d(prices) <= optimum <= feasible cost  for every
   price vector given, and the reverse for maximization, within TOLERANCE (below). A claimed bound must also not
   exceed the exact d at the same prices (minimization; not fall below it for maximization): a feasible point of an
   approximately solved relaxed subproblem, a restricted pool or an interrupted solve overestimates d and is NOT a
   bound, even when it happens to lie below the optimum. A "feasible cost" counts only for a point that satisfies
   every row of the model (a relaxed solution that overloads a coupling row is not feasible).

4. The reference price loop (`price_loop`): projected subgradient from a finite price vector with a bounded, scaled
   step t_k = min(max_step, step0 / (1 + k)) / max(1, ||s||); a gap-based (Polyak) step theta * (UB - LB) / ||s||^2
   only with a verified feasible objective AND a valid bound; it stops on time, the iteration limit, stagnation of the
   best valid bound, zero residual (complementary slackness: the relaxed point is optimal for the original) and any
   invalid numeric state (a non-finite value, residual, step or price), keeping the best VALID bound found: an
   iteration whose subproblem was not solved exactly (oracle "exact": false) is guidance only and never a bound.

5. A4's proposal (`parse_proposal`, PROPOSAL_VERSION 1): coupling constraints by requirement id (a non-empty subset of
   A1's plan "coupling"), each with its orientation, its normal form and its multiplier domain (checked against the
   orientation); the objective sense (the problem's); the retained requirement ids (every constraint not relaxed);
   the feasible set X; the subproblems with their accuracy (exact, approximate, heuristic) and pool (full,
   restricted); the recovery (repair, reroute, reject, reassign, restricted-master; keeps_best true); the steps
   (initial, rule, bounded, gap_based); the stop conditions (time and numeric required); the claims (lower-bound for a
   minimization, upper-bound for a maximization, pruning, optimality; basis exact-subproblems or independent) and the
   argument. A claim resting on inexact subproblems is marked "guidance"; a pruning or optimality claim needs a bound
   claim; a gap-based step needs a bound claim. Every version has its own SHA-256 (`proposal_digest`); `remove_claims`
   and `mark_proved` make a new version; "proof" is "guidance", "claimed", "proved", "rejected" or "refuted"
   (`proof_status`). Only proved claims may drive pruning, an early stop or a gap-based step (`claims_allowed`).

6. Model-facing templates (TEMPLATES): A4's system prompt and proposal format, A2's integration rules and A5's C4 task,
   bound by the frozen protocol through fora.strategy.templates().

TOLERANCE: two values a, b are ordered "a <= b" when a <= b + TOLERANCE * max(1, |a|, |b|) (relative, 1e-6, as the fixed
cut validator's).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from dataclasses import dataclass, field

TOLERANCE = 1e-6
MAX_BLOCK_POINTS = 1 << 18  # domain points enumerated per block
MAX_POINTS = 1 << 20  # combinations of block points enumerated for the exact optimum
INF = float("inf")


class RelaxationError(ValueError):
    """A declared relaxation or price vector that cannot be evaluated (malformed, an ambiguous relaxed row, a price
    outside its domain, a domain that cannot be enumerated)."""


class TooLarge(RelaxationError):
    """Exact enumeration would exceed MAX_BLOCK_POINTS / MAX_POINTS: the case is too large to check."""


def slack(*values: float) -> float:
    """The documented tolerance for comparing `values` (TOLERANCE relative to max(1, |value|))."""
    return TOLERANCE * max([1.0] + [abs(v) for v in values if math.isfinite(v)])


def at_most(a: float, b: float) -> bool:
    """a <= b within the tolerance (infinite values compare exactly)."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return a <= b
    return a <= b + slack(a, b)


# ------------------------------------------------------------------------------------- 1. sign conventions


@dataclass
class Row:
    """A relaxed row in minimization form: g(x) = coefs . x - rhs <= 0 (kind "g") or h(x) = coefs . x - rhs = 0
    (kind "h"). `index`: the row's index in the model's constraints; `orientation`: the original sense ("<=", ">=",
    "=="); `requirement`: the requirement id it enforces, when declared."""

    index: int
    kind: str
    orientation: str
    coefs: dict[int, float]
    rhs: float
    requirement: str | None = None

    @property
    def domain(self) -> str:
        return "nonnegative" if self.kind == "g" else "free"


@dataclass
class Normalized:
    sense: str  # the original sense
    sign: float  # +1 minimize, -1 maximize: the minimization form is sign * f
    names: list[str]
    domains: list[tuple]  # the finite values each variable may take
    objective: dict[int, float]  # minimization form
    constant: float  # minimization form
    retained: list[tuple[dict[int, float], float, float]]  # (coefs, lo, hi): the rows of X
    relaxed: list[Row]
    blocks: list[list[int]] = field(default_factory=list)

    def to_original(self, value: float) -> float:
        """A minimization-form value (a bound or an objective) in the original sense."""
        return self.sign * value

    def bound_kind(self) -> str:
        return "lower" if self.sign > 0 else "upper"


def _number(value, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RelaxationError(f"{where} must be a number, not {value!r}")
    return float(value)


def _domain(name: str, spec) -> tuple:
    spec = list(spec) if isinstance(spec, (list, tuple)) else [spec]
    lb = -INF if len(spec) < 1 or spec[0] is None else _number(spec[0], f"variable {name!r} lower bound")
    ub = INF if len(spec) < 2 or spec[1] is None else _number(spec[1], f"variable {name!r} upper bound")
    kind = str(spec[2]).upper() if len(spec) > 2 else "C"
    if kind == "B":
        lb, ub, kind = max(lb, 0.0), min(ub, 1.0), "I"
    if lb > ub:
        raise RelaxationError(f"variable {name!r} has an empty domain [{lb:g}, {ub:g}]")
    if kind == "I":
        if not (math.isfinite(lb) and math.isfinite(ub)):
            raise RelaxationError(f"integer variable {name!r} needs finite bounds to be enumerated")
        low, high = math.ceil(lb - 1e-9), math.floor(ub + 1e-9)
        if high < low:
            raise RelaxationError(f"integer variable {name!r} has no integer value in [{lb:g}, {ub:g}]")
        if high - low + 1 > MAX_BLOCK_POINTS:
            raise TooLarge(f"integer variable {name!r} has {high - low + 1} values")
        return tuple(range(int(low), int(high) + 1))
    if lb == ub and math.isfinite(lb):
        return (lb,)
    raise RelaxationError(f"continuous variable {name!r} cannot be enumerated (fix it or make it integer)")


def _row(index: int, row, positions: dict[str, int]) -> tuple[dict[int, float], float, float]:
    if not isinstance(row, (list, tuple)) or len(row) != 3:
        raise RelaxationError(f"constraint {index} is not [coefs, lo, hi]")
    coefs, lo, hi = row
    if not isinstance(coefs, dict):
        raise RelaxationError(f"constraint {index}: coefficients must be a {{name: coef}} map")
    out: dict[int, float] = {}
    for name, coef in coefs.items():
        if name not in positions:
            raise RelaxationError(f"constraint {index} uses unknown variable {name!r}")
        value = _number(coef, f"constraint {index} coefficient of {name!r}")
        if not math.isfinite(value):
            raise RelaxationError(f"constraint {index}: coefficient of {name!r} is not finite")
        out[positions[name]] = out.get(positions[name], 0.0) + value
    lo = -INF if lo is None else _number(lo, f"constraint {index} lower side")
    hi = INF if hi is None else _number(hi, f"constraint {index} upper side")
    return out, lo, hi


def normalize(model: dict, relaxed, *, requirements: dict | None = None) -> Normalized:
    """The minimization form of `model` (export_model shape) with the rows `relaxed` (indices; or {index: requirement
    id}) dualized and every other row and domain kept in X. `requirements` {index: id} names the requirement of each
    relaxed row. Raises RelaxationError on a malformed model, an unknown or ambiguous relaxed row, or a domain that
    cannot be enumerated."""
    if not isinstance(model, dict):
        raise RelaxationError("the model must be a dict in export_model's shape")
    sense = str(model.get("sense", "minimize")).strip().lower()
    if sense not in ("minimize", "maximize"):
        raise RelaxationError(f'"sense" must be "minimize" or "maximize", not {sense!r}')
    sign = 1.0 if sense == "minimize" else -1.0
    variables = model.get("variables")
    if not isinstance(variables, dict) or not variables:
        raise RelaxationError('"variables" must be a non-empty {name: [lb, ub, type]} map')
    names = [str(n) for n in variables]
    positions = {n: i for i, n in enumerate(names)}
    domains = [_domain(n, spec) for n, spec in zip(names, variables.values())]
    objective: dict[int, float] = {}
    for name, coef in (model.get("objective") or {}).items():
        if name not in positions:
            raise RelaxationError(f"the objective uses unknown variable {name!r}")
        objective[positions[name]] = objective.get(positions[name], 0.0) + sign * _number(coef, f"objective of {name!r}")
    constant = sign * _number(model.get("constant") or 0.0, '"constant"')
    rows = [_row(k, row, positions) for k, row in enumerate(model.get("constraints") or [])]
    names_of = dict(relaxed) if isinstance(relaxed, dict) else {}
    names_of |= {int(k): v for k, v in (requirements or {}).items()}
    chosen = sorted({int(k) for k in (relaxed.keys() if isinstance(relaxed, dict) else relaxed or [])})
    for k in chosen:
        if not 0 <= k < len(rows):
            raise RelaxationError(f"relaxed row {k} does not exist (the model has {len(rows)} rows)")
    out_rows: list[Row] = []
    for k in chosen:
        coefs, lo, hi = rows[k]
        requirement = names_of.get(k)
        requirement = str(requirement) if requirement is not None else None
        if math.isfinite(lo) and math.isfinite(hi):
            if lo != hi:
                raise RelaxationError(f"relaxed row {k} has two different finite sides [{lo:g}, {hi:g}]: declare it as "
                                      "two rows (a <= row and a >= row), each with its own nonnegative multiplier")
            out_rows.append(Row(k, "h", "==", dict(coefs), lo, requirement))
        elif math.isfinite(hi):
            out_rows.append(Row(k, "g", "<=", dict(coefs), hi, requirement))
        elif math.isfinite(lo):
            out_rows.append(Row(k, "g", ">=", {i: -a for i, a in coefs.items()}, -lo, requirement))
        else:
            raise RelaxationError(f"relaxed row {k} has no finite side: nothing to price")
    retained = [rows[k] for k in range(len(rows)) if k not in set(chosen)]
    norm = Normalized(sense, sign, names, domains, objective, constant, retained, out_rows)
    norm.blocks = _components(len(names), retained)
    return norm


def _components(n: int, rows) -> list[list[int]]:
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for coefs, _lo, _hi in rows:
        members = list(coefs)
        for other in members[1:]:
            a, b = find(members[0]), find(other)
            if a != b:
                parent[b] = a
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [sorted(g) for g in sorted(groups.values(), key=min)]


def prices_of(norm: Normalized, prices) -> list[float]:
    """The price vector aligned with norm.relaxed, from {row index: value} (missing rows price 0) or a list in that
    order. Raises RelaxationError for a non-finite price or a negative inequality price (outside its domain)."""
    if prices is None:
        values = [0.0] * len(norm.relaxed)
    elif isinstance(prices, dict):
        given = {int(k): v for k, v in prices.items()}
        unknown = sorted(set(given) - {r.index for r in norm.relaxed})
        if unknown:
            raise RelaxationError(f"prices for rows {unknown} that are not relaxed")
        values = [given.get(r.index, 0.0) for r in norm.relaxed]
    else:
        values = list(prices)
        if len(values) != len(norm.relaxed):
            raise RelaxationError(f"{len(values)} prices for {len(norm.relaxed)} relaxed rows")
    out = []
    for row, value in zip(norm.relaxed, values):
        value = _number(value, f"the price of row {row.index}")
        if not math.isfinite(value):
            raise RelaxationError(f"the price of row {row.index} is not finite")
        if row.kind == "g" and value < 0:
            raise RelaxationError(f"the price of inequality row {row.index} is {value:g}: inequality multipliers are "
                                  "nonnegative")
        out.append(value)
    return out


def price_map(norm: Normalized, values: list[float]) -> dict[int, float]:
    return {row.index: v for row, v in zip(norm.relaxed, values)}


# -------------------------------------------------------------------------------------- 2. exact evaluation


def _row_holds(coefs: dict[int, float], lo: float, hi: float, x) -> bool:
    lhs = sum(a * x[i] for i, a in coefs.items())
    tol = slack(lo if math.isfinite(lo) else 0.0, hi if math.isfinite(hi) else 0.0,
                sum(abs(a * x[i]) for i, a in coefs.items()))
    return lo - tol <= lhs <= hi + tol


def _block_points(norm: Normalized, block: list[int]) -> list[tuple]:
    """Every assignment of the block's variables that satisfies the retained rows lying in the block."""
    size = 1
    for i in block:
        size *= len(norm.domains[i])
        if size > MAX_BLOCK_POINTS:
            raise TooLarge(f"a block of {len(block)} variables has more than {MAX_BLOCK_POINTS} points")
    members = set(block)
    rows = [r for r in norm.retained if r[0] and set(r[0]) <= members]
    empty_rows = [r for r in norm.retained if not r[0]]
    for _coefs, lo, hi in empty_rows:
        if not (lo - slack(lo) <= 0.0 <= hi + slack(hi)):
            return []  # a constant row that fails: X is empty
    x = [0.0] * len(norm.names)
    out = []
    for values in itertools.product(*(norm.domains[i] for i in block)):
        for i, v in zip(block, values):
            x[i] = v
        if all(_row_holds(c, lo, hi, x) for c, lo, hi in rows):
            out.append(values)
    return out


def residuals(norm: Normalized, x) -> list[float]:
    """g(x) and h(x) of every relaxed row, in norm.relaxed's order."""
    return [sum(a * x[i] for i, a in row.coefs.items()) - row.rhs for row in norm.relaxed]


def objective_min(norm: Normalized, x) -> float:
    return norm.constant + sum(a * x[i] for i, a in norm.objective.items())


def lagrangian(norm: Normalized, x, prices) -> float:
    """L(x, prices) in minimization form."""
    values = prices_of(norm, prices)
    return objective_min(norm, x) + sum(p * r for p, r in zip(values, residuals(norm, x)))


@dataclass
class Dual:
    value: float  # d(prices), minimization form (+inf: X is empty)
    x: list | None  # a minimizer of the Lagrangian over X
    exact: bool = True

    def bound(self, norm: Normalized) -> float:
        """The bound in the original sense: a lower bound (minimize) or an upper bound (maximize)."""
        return norm.to_original(self.value)


def dual(norm: Normalized, prices=None, *, points: dict | None = None) -> Dual:
    """The exact dual function d(prices) = min over X of L: per block the exact minimum over its enumerated feasible
    points, plus the constants. `points` caches the blocks' points between calls."""
    values = prices_of(norm, prices)
    cost = dict(norm.objective)
    constant = norm.constant
    for row, p in zip(norm.relaxed, values):
        constant -= p * row.rhs
        for i, a in row.coefs.items():
            cost[i] = cost.get(i, 0.0) + p * a
    cache = points if points is not None else {}
    x = [0.0] * len(norm.names)
    total = constant
    for k, block in enumerate(norm.blocks):
        found = cache.get(k)
        if found is None:
            found = cache[k] = _block_points(norm, block)
        if not found:
            return Dual(INF, None)
        best, best_value = None, INF
        for values_ in found:
            value = sum(cost.get(i, 0.0) * v for i, v in zip(block, values_))
            if value < best_value:
                best, best_value = values_, value
        for i, v in zip(block, best):
            x[i] = v
        total += best_value
    return Dual(total, x)


@dataclass
class Optimum:
    value: float | None  # in the original sense; None: no feasible point
    x: list | None
    points: int  # combinations enumerated


def feasible(norm: Normalized, x) -> str | None:
    """The first way `x` violates the model (a domain, a retained row or a relaxed row in its original form), or None."""
    for i, v in enumerate(x):
        if not any(abs(v - d) <= slack(v, d) for d in norm.domains[i]):
            return f"{norm.names[i]} = {v:g} is outside its domain"
    for k, (coefs, lo, hi) in enumerate(norm.retained):
        if not _row_holds(coefs, lo, hi, x):
            return f"a retained row ({k} of X) is violated"
    for row, value in zip(norm.relaxed, residuals(norm, x)):
        limit = slack(row.rhs, sum(abs(a * x[i]) for i, a in row.coefs.items()))
        if (row.kind == "g" and value > limit) or (row.kind == "h" and abs(value) > limit):
            return (f"relaxed row {row.index} ({row.orientation}"
                    + (f", {row.requirement}" if row.requirement else "") + f") is violated by {value:g}")
    return None


def _relaxed_hold(norm: Normalized, x) -> bool:
    for row, value in zip(norm.relaxed, residuals(norm, x)):
        limit = slack(row.rhs, sum(abs(a * x[i]) for i, a in row.coefs.items()))
        if (row.kind == "g" and value > limit) or (row.kind == "h" and abs(value) > limit):
            return False
    return True


def optimum(norm: Normalized, *, points: dict | None = None) -> Optimum:
    """The exact optimum over every row (the original problem as declared), by enumeration of the blocks' points."""
    cache = points if points is not None else {}
    lists = []
    total = 1
    for k, block in enumerate(norm.blocks):
        found = cache.get(k)
        if found is None:
            found = cache[k] = _block_points(norm, block)
        if not found:
            return Optimum(None, None, 0)
        lists.append(found)
        total *= len(found)
        if total > MAX_POINTS:
            raise TooLarge(f"more than {MAX_POINTS} combinations of block points")
    best, best_value, count = None, INF, 0
    x = [0.0] * len(norm.names)
    for combo in itertools.product(*lists):
        count += 1
        for block, values in zip(norm.blocks, combo):
            for i, v in zip(block, values):
                x[i] = v
        if not _relaxed_hold(norm, x):
            continue
        value = objective_min(norm, x)
        if value < best_value:
            best, best_value = list(x), value
    if best is None:
        return Optimum(None, None, count)
    return Optimum(norm.to_original(best_value), best, count)


def point_of(norm: Normalized, values: dict) -> list[float]:
    """A {name: value} map (to_variables) as a point; names the model does not have are an error, missing ones 0."""
    unknown = [n for n in values if n not in set(norm.names)]
    if unknown:
        raise RelaxationError(f"{len(unknown)} names that are not model variables, e.g. {unknown[:3]}")
    positions = {n: i for i, n in enumerate(norm.names)}
    x = [0.0] * len(norm.names)
    for name, value in values.items():
        x[positions[name]] = _number(value, f"the value of {name!r}")
    return x


# --------------------------------------------------------------------------------------- 3. bound validity


def sample_prices(norm: Normalized, *, seed: int = 0, count: int = 3, scale: float = 1.0) -> list[list[float]]:
    """Deterministic price vectors in the multipliers' domains: zero, then `count` draws (inequality prices in [0,
    scale], equality prices in [-scale, scale]: both signs)."""
    rng = random.Random(seed)
    out = [[0.0] * len(norm.relaxed)]
    for _ in range(count):
        out.append([rng.uniform(0.0, scale) if row.kind == "g" else rng.uniform(-scale, scale) for row in norm.relaxed])
    return out


def check(model: dict, relaxed, *, prices=None, feasible_point=None, claimed=None, optimum_value=None,
          requirements: dict | None = None, orientation: dict | None = None, sense: str | None = None) -> dict:
    """Check the bound ordering of a declared relaxation on one tiny instance.

    `prices`: price vectors ({row index: value} or lists; default `sample_prices`); `feasible_point`: a {name: value}
    point of a validated original solution (to_variables); `claimed`: [(prices, value)] bounds an author claims at those
    prices (original sense); `optimum_value`: an independently proven optimum (e.g. A5's enumeration of a tiny case),
    compared with the model's own; `orientation`: {requirement id: "<=" | ">=" | "=="} as declared by the proposal,
    compared with all relaxed rows. `sense`: the proposal's objective direction, independently of the model's.
    Minimization: every d <= optimum <= feasible cost and every claim <= its exact d;
    maximization reversed. Returns {"status": "valid" | "refuted" | "unchecked", "sense", "bound": "lower"|"upper",
    "optimum", "model_optimum", "feasible", "duals": [{prices, value, bound}], "claims": [...], "violations",
    "why"}: "refuted" names every violated ordering, "unchecked" says why nothing could be decided (a malformed model,
    an enumeration too large)."""
    out = {"status": "unchecked", "sense": None, "bound": None, "optimum": None, "model_optimum": None,
           "feasible": None, "duals": [], "claims": [], "violations": [], "why": "", "tolerance": TOLERANCE}
    try:
        norm = normalize(model, relaxed, requirements=requirements)
    except RelaxationError as error:
        out["why"] = f"the declared relaxation cannot be evaluated: {error}"
        return out
    out.update(sense=norm.sense, bound=norm.bound_kind())
    violations = out["violations"]
    if sense is not None and norm.sense != sense:
        violations.append(f"the declared model uses {norm.sense} but the proposal uses {sense}")
    if orientation is not None:
        covered = {row.requirement for row in norm.relaxed}
        if not covered or covered != set(orientation):
            violations.append("the relaxed rows must cover exactly the proposed coupling requirements "
                              f"{sorted(orientation)} (found {sorted(map(str, covered))})")
    for row in norm.relaxed:
        declared = (orientation or {}).get(row.requirement) if row.requirement else None
        if declared is not None and declared != row.orientation:
            violations.append(f"relaxed row {row.index} ({row.requirement}) is a {row.orientation} row, but the proposal "
                              f"declares {declared}: the sign of its multiplier would be wrong")
    cache: dict = {}
    try:
        best = optimum(norm, points=cache)
        vectors = [prices_of(norm, p) for p in prices] if prices is not None else sample_prices(norm)
        duals = [(v, dual(norm, v, points=cache)) for v in vectors]
        claims = [(prices_of(norm, p), float(value), dual(norm, p, points=cache)) for p, value in (claimed or [])]
    except RelaxationError as error:
        out["why"] = f"{type(error).__name__}: {error}"
        out["violations"] = violations
        if violations:
            out["status"] = "refuted"
        return out
    opt = best.value
    out["model_optimum"] = opt
    reference = opt
    if optimum_value is not None:
        out["optimum"] = float(optimum_value)
        reference = float(optimum_value)
        if opt is None or not (at_most(opt, reference) and at_most(reference, opt)):
            violations.append(f"the declared model's optimum {opt} differs from the independently proven optimum "
                              f"{reference:g}: the model is not the problem (a retained constraint too strong, a "
                              "missing constant or a wrong domain)")
    else:
        out["optimum"] = opt
    lower = norm.sign > 0

    def ordered(bound: float, value: float) -> bool:  # bound on the right side of value
        return at_most(bound, value) if lower else at_most(value, bound)

    for vector, found in duals:
        bound = found.bound(norm)
        out["duals"].append({"prices": price_map(norm, vector), "value": found.value, "bound": bound})
        if reference is not None and not ordered(bound, reference):
            violations.append(f"the dual bound {bound:g} at prices {price_map(norm, vector)} is on the wrong side of the "
                              f"optimum {reference:g} ({norm.bound_kind()} bound expected)")
    for vector, value, found in claims:
        exact = found.bound(norm)
        row = {"prices": price_map(norm, vector), "claimed": value, "exact": exact}
        if not math.isfinite(value) or not math.isfinite(exact):
            violations.append(f"non-finite claimed or exact bound at prices {price_map(norm, vector)}")
            row["valid"] = False
        elif not ordered(value, exact):
            violations.append(f"the claimed {norm.bound_kind()} bound {value:g} at prices {price_map(norm, vector)} is "
                              f"beyond the exact dual value {exact:g}: not a bound (an approximately solved, restricted "
                              "or interrupted subproblem, or a missing constant)")
            row["valid"] = False
        elif reference is not None and not ordered(value, reference):
            violations.append(f"the claimed bound {value:g} is on the wrong side of the optimum {reference:g}")
            row["valid"] = False
        else:
            row["valid"] = True
        out["claims"].append(row)
    if feasible_point is not None:
        try:
            x = point_of(norm, feasible_point)
        except RelaxationError as error:
            violations.append(f"the feasible point cannot be read: {error}")
            x = None
        if x is not None:
            broken = feasible(norm, x)
            if broken:
                violations.append(f"the point given as feasible violates the original model ({broken}): it is not a "
                                  "feasible cost")
            else:
                cost = norm.to_original(objective_min(norm, x))
                out["feasible"] = cost
                if reference is not None and not (at_most(reference, cost) if lower else at_most(cost, reference)):
                    violations.append(f"the feasible cost {cost:g} beats the optimum {reference:g}")
    if violations:
        out.update(status="refuted", why="; ".join(violations)[:2000])
    elif reference is None:
        out["why"] = "the declared problem has no feasible point here: nothing to order"
        out["status"] = "valid" if all(d["value"] == INF for d in out["duals"]) or not out["duals"] else "unchecked"
    else:
        out.update(status="valid", why=f"{len(out['duals'])} dual value(s) and {len(out['claims'])} claim(s) ordered "
                                       f"against the optimum {reference:g} within the tolerance")
    return out


# ------------------------------------------------------------------------------------ 4. the price loop

STOPS = ("time", "iterations", "stagnation", "zero-residual", "numeric", "infeasible")


def _finite(*values) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def price_loop(norm: Normalized, *, oracle=None, prices=None, step0: float = 1.0, max_step: float = 10.0,
               iterations: int = 100, seconds: float | None = None, clock=time.monotonic, stagnation: int = 20,
               verified: float | None = None, theta: float = 1.0) -> dict:
    """The reference projected-subgradient loop (module docstring, 4). `oracle(norm, prices) -> Dual` evaluates the
    relaxed subproblems (default: the exact `dual`); a Dual with exact=False (a restricted pool, a heuristic, an
    interrupted solve) is used for the step but is guidance only, never a bound. `verified`: the objective (original
    sense) of an independently validated feasible solution, which enables the gap-based step once a valid bound
    exists. Returns {"bound" (original sense, None without a valid one), "prices" (at the bound), "stop", "history",
    "valid_iterations", "guidance_iterations", "step_rule"}."""
    oracle = oracle or (lambda n, p: dual(n, p))
    start = clock()
    record: dict = {"bound": None, "prices": None, "stop": "iterations", "history": [], "valid_iterations": 0,
                    "guidance_iterations": 0, "step_rule": "bounded scaled"}
    try:
        current = prices_of(norm, prices)
    except RelaxationError as error:
        record.update(stop="numeric", why=str(error))
        return record
    best_min, since = None, 0
    upper = None if verified is None else norm.sign * float(verified)  # minimization form
    for k in range(max(0, int(iterations))):
        if seconds is not None and clock() - start >= seconds:
            record["stop"] = "time"
            break
        try:
            found = oracle(norm, current)
        except RelaxationError as error:
            record.update(stop="numeric", why=str(error))
            break
        value = found.value
        if found.x is None and value == INF and found.exact:
            record.update(stop="infeasible", why="X is empty: the declared problem has no feasible point")
            break
        if found.x is None or not _finite(value):
            record.update(stop="numeric", why=f"the relaxed subproblem gave no finite value ({value!r})")
            break
        res = residuals(norm, found.x)
        direction = [r if (row.kind == "h" or p > 0 or r > 0) else 0.0 for row, p, r in zip(norm.relaxed, current, res)]
        size = math.sqrt(sum(d * d for d in direction))
        if not _finite(size, *res):
            record.update(stop="numeric", why="a non-finite residual")
            break
        row = {"k": k, "value": value, "exact": bool(found.exact), "residual": size}
        if found.exact:
            record["valid_iterations"] += 1
            if best_min is None or value > best_min + slack(value, best_min):
                best_min, since = value, 0
                record.update(bound=norm.to_original(value), prices=price_map(norm, current))
            else:
                since += 1
        else:
            record["guidance_iterations"] += 1
            since += 1
        if size == 0.0:
            record["history"].append(row | {"step": 0.0})
            record["stop"] = "zero-residual"
            break
        if upper is not None and best_min is not None:  # gap-based only with a verified UB and a valid bound
            step = min(max_step, theta * max(0.0, upper - best_min) / (size * size))
            record["step_rule"] = "gap-based (verified feasible objective and valid bound)"
        else:
            step = min(max_step, step0 / (1.0 + k)) / max(1.0, size)
        row["step"] = step
        record["history"].append(row)
        nxt = [p + step * d for p, d in zip(current, direction)]
        nxt = [max(0.0, p) if r.kind == "g" else p for r, p in zip(norm.relaxed, nxt)]
        if not _finite(step, *nxt):
            record.update(stop="numeric", why="a non-finite step or price")
            break
        current = nxt
        if since >= max(1, int(stagnation)):
            record["stop"] = "stagnation"
            break
    record["valid"] = record["bound"] is not None
    return record


# ------------------------------------------------------------------------------------ 5. A4's proposal

PROPOSAL_VERSION = 1
ORIENTATIONS = ("<=", ">=", "==")
ACCURACIES = ("exact", "approximate", "heuristic")
POOLS = ("full", "restricted")
RECOVERIES = ("repair", "reroute", "reject", "reassign", "restricted-master")
STOP_CONDITIONS = ("time", "iterations", "stagnation", "zero-residual", "numeric")
REQUIRED_STOPS = ("time", "numeric")
CLAIM_KINDS = ("lower-bound", "upper-bound", "pruning", "optimality")
BASES = ("exact-subproblems", "independent")
# proof statuses: "guidance" (no bound is claimed, or every claim rests on inexact values), "claimed" (bound claims
# await C4 and the tiny-case checks), "proved" (A5's sound verdict and valid tiny-case checks), "rejected" (C4 did not
# accept the claims: they were removed), "refuted" (a tiny-case check contradicted them: removed)
STATUSES = ("guidance", "claimed", "proved", "rejected", "refuted")
MIN_TEXT = 12


def _text(value, where: str, *, required: bool = True) -> str:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        value = "\n".join(value)
    text = value.strip() if isinstance(value, str) else ""
    if required and len(text) < MIN_TEXT:
        raise ValueError(f"{where} must be a description of at least {MIN_TEXT} characters")
    return text


def multiplier_domain(orientation: str) -> str:
    """The multiplier domain of a relaxed constraint (after normalization; the same for both senses)."""
    return "free" if orientation == "==" else "nonnegative"


def normal_form(orientation: str) -> str:
    return {"<=": "g(x) = a.x - b <= 0", ">=": "g(x) = b - a.x <= 0", "==": "h(x) = a.x - b = 0"}[orientation]


def parse_proposal(data, *, direction: str, requirements: dict[str, str], coupling: list[str] | None = None) -> dict:
    """Validate A4's decomposition proposal (PROPOSAL_FORMAT) strictly; ValueError names the first defect. `direction`:
    the problem's sense; `requirements`: id -> kind of the formulation; `coupling`: the plan's coupling ids (A1), of
    which the proposal's must be a non-empty subset. Returns the normalized proposal (PROPOSAL_VERSION, proof status
    derived, "version" 1)."""
    if not isinstance(data, dict):
        raise ValueError("the proposal must be a JSON object")
    direction = str(direction).strip().lower()
    sense = str(data.get("sense") or "").strip().lower()
    if sense not in ("minimize", "maximize"):
        raise ValueError('"sense" must be "minimize" or "maximize"')
    if sense != direction:
        raise ValueError(f'"sense" is {sense!r} but the problem {direction}s: state the objective in its own sense')
    rows = data.get("coupling")
    if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
        raise ValueError('"coupling" must be a non-empty list of {"requirement", "orientation", "expression", '
                         '"multiplier"} objects')
    constraints = {i for i, kind in requirements.items() if kind == "constraint"}
    clean, seen = [], set()
    for k, row in enumerate(rows, 1):
        rid = str(row.get("requirement") or "").strip().upper()
        if rid not in requirements:
            raise ValueError(f'coupling {k}: unknown requirement id {rid!r}')
        if rid not in constraints:
            raise ValueError(f'coupling {k}: {rid} is not a constraint requirement')
        if coupling is not None and rid not in coupling:
            raise ValueError(f"coupling {k}: {rid} is not one of the plan's coupling constraints {coupling} (A1 "
                             "identifies them)")
        if rid in seen:
            raise ValueError(f"coupling {k}: {rid} is named twice")
        seen.add(rid)
        orientation = str(row.get("orientation") or "").strip()
        if orientation not in ORIENTATIONS:
            raise ValueError(f'coupling {k} ({rid}): "orientation" must be one of {list(ORIENTATIONS)}')
        expected = multiplier_domain(orientation)
        declared = str(row.get("multiplier") or "").strip().lower()
        if declared not in ("nonnegative", "free"):
            raise ValueError(f'coupling {k} ({rid}): "multiplier" must be "nonnegative" or "free"')
        if declared != expected:
            raise ValueError(f"coupling {k} ({rid}): a {orientation} constraint normalized to {normal_form(orientation)} "
                             f"has a {expected} multiplier, not {declared}")
        clean.append({"requirement": rid, "orientation": orientation,
                      "expression": _text(row.get("expression"), f"coupling {k} ({rid}) \"expression\""),
                      "normal_form": normal_form(orientation), "multiplier": expected})
    retained = data.get("retained")
    if isinstance(retained, str):
        retained = [retained]
    if not isinstance(retained, list) or not all(isinstance(r, str) for r in retained):
        raise ValueError('"retained" must list the requirement ids kept in the subproblems\' feasible set X')
    retained = list(dict.fromkeys(r.strip().upper() for r in retained if r.strip()))
    unknown = [r for r in retained if r not in requirements]
    if unknown:
        raise ValueError(f'"retained" names unknown requirement ids {unknown}')
    both = sorted(set(retained) & seen)
    if both:
        raise ValueError(f'{both} cannot be both relaxed ("coupling") and retained')
    missing = sorted(constraints - seen - set(retained))
    if missing:
        raise ValueError(f'"retained" must keep every constraint that is not relaxed in X; missing {missing}')
    subproblems = data.get("subproblems")
    if not isinstance(subproblems, list) or not subproblems or not all(isinstance(s, dict) for s in subproblems):
        raise ValueError('"subproblems" must be a non-empty list of {"name", "decomposes_by", "method", "accuracy", '
                         '"pool"} objects')
    subs = []
    for k, sub in enumerate(subproblems, 1):
        accuracy = str(sub.get("accuracy") or "").strip().lower()
        pool = str(sub.get("pool") or "full").strip().lower()
        if accuracy not in ACCURACIES:
            raise ValueError(f'subproblem {k}: "accuracy" must be one of {list(ACCURACIES)}')
        if pool not in POOLS:
            raise ValueError(f'subproblem {k}: "pool" must be one of {list(POOLS)}')
        subs.append({"name": _text(sub.get("name"), f"subproblem {k} \"name\"", required=False) or f"subproblem {k}",
                     "decomposes_by": _text(sub.get("decomposes_by"), f'subproblem {k} "decomposes_by"', required=False),
                     "method": _text(sub.get("method"), f'subproblem {k} "method"'), "accuracy": accuracy, "pool": pool})
    recovery = data.get("recovery")
    if not isinstance(recovery, dict):
        raise ValueError('"recovery" must be an object {"algorithm", "description", "keeps_best"}')
    algorithm = recovery.get("algorithm")
    algorithm = [algorithm] if isinstance(algorithm, str) else algorithm
    if not isinstance(algorithm, list) or not algorithm:
        raise ValueError(f'"recovery" "algorithm" must name at least one of {list(RECOVERIES)}')
    algorithm = list(dict.fromkeys(str(a).strip().lower() for a in algorithm))
    wrong = [a for a in algorithm if a not in RECOVERIES]
    if wrong:
        raise ValueError(f'"recovery" "algorithm" names unknown methods {wrong}; use {list(RECOVERIES)}')
    if recovery.get("keeps_best") is not True:
        raise ValueError('"recovery" "keeps_best" must be true: the independently validated best answer is kept when '
                         "recovery fails")
    steps = data.get("steps")
    if not isinstance(steps, dict):
        raise ValueError('"steps" must be an object {"initial", "rule", "bounded", "gap_based"}')
    gap_based = steps.get("gap_based", False)
    if not isinstance(gap_based, bool):
        raise ValueError('"steps" "gap_based" must be true or false')
    stops = data.get("stop")
    stops = [stops] if isinstance(stops, str) else stops
    if not isinstance(stops, list):
        raise ValueError(f'"stop" must list stop conditions from {list(STOP_CONDITIONS)}')
    stops = list(dict.fromkeys(str(s).strip().lower() for s in stops))
    wrong = [s for s in stops if s not in STOP_CONDITIONS]
    if wrong:
        raise ValueError(f'"stop" names unknown conditions {wrong}; use {list(STOP_CONDITIONS)}')
    absent = [s for s in REQUIRED_STOPS if s not in stops]
    if absent:
        raise ValueError(f'"stop" must include {absent}: the price loop stops on time and on any invalid numeric state')
    claims_in = data.get("claims") or []
    if not isinstance(claims_in, list) or not all(isinstance(c, dict) for c in claims_in):
        raise ValueError('"claims" must be a list of {"kind", "statement", "basis", "justification"} objects')
    inexact = [s["name"] for s in subs if s["accuracy"] != "exact" or s["pool"] != "full"]
    right = "lower-bound" if sense == "minimize" else "upper-bound"
    claims = []
    for k, claim in enumerate(claims_in, 1):
        kind = str(claim.get("kind") or "").strip().lower()
        if kind not in CLAIM_KINDS:
            raise ValueError(f'claim {k}: "kind" must be one of {list(CLAIM_KINDS)}')
        if kind in ("lower-bound", "upper-bound") and kind != right:
            raise ValueError(f"claim {k}: a relaxation of a {sense} problem gives {right}s only; a {kind} comes from a "
                             "validated feasible solution, never from the relaxation")
        basis = str(claim.get("basis") or "").strip().lower()
        if basis not in BASES:
            raise ValueError(f'claim {k}: "basis" must be one of {list(BASES)}')
        justification = _text(claim.get("justification"), f'claim {k} "justification"', required=basis == "independent")
        row = {"id": f"K{k}", "kind": kind, "statement": _text(claim.get("statement"), f'claim {k} "statement"'),
               "basis": basis, "justification": justification, "status": "claimed"}
        if basis == "exact-subproblems" and inexact:
            row.update(status="guidance", why=f"rests on subproblems that are not solved exactly over the full domain "
                                              f"({', '.join(inexact)}): a feasible point of an approximate or restricted "
                                              "subproblem is not a bound")
        claims.append(row)
    if any(c["kind"] in ("pruning", "optimality") for c in claims) and not any(c["kind"] == right for c in claims):
        raise ValueError(f"a pruning or optimality claim needs a {right} claim it rests on")
    for c in claims:
        if c["kind"] in ("pruning", "optimality") and c["status"] == "claimed" and not any(
                b["kind"] == right and b["status"] == "claimed" for b in claims):
            c.update(status="guidance", why=f"no valid {right} claim to rest on")
    if gap_based and not any(c["kind"] == right and c["status"] == "claimed" for c in claims):
        raise ValueError(f'"steps" "gap_based" needs a verified feasible objective and a valid {right}: without a '
                         f"{right} claim on exact subproblems use the bounded scaled step")
    proposal = {
        "version": 1, "schema": PROPOSAL_VERSION, "sense": sense,
        "normalized": {"sense": "minimize", "negated": sense == "maximize",
                       "bounds": f"d(lambda, mu) is a lower bound of the minimization form; reported as a {right} in "
                                 "the original sense"},
        "coupling": clean, "retained": retained,
        "feasible_set": _text(data.get("feasible_set"), '"feasible_set"'),
        "subproblems": subs,
        "recovery": {"algorithm": algorithm, "description": _text(recovery.get("description"), '"recovery" "description"'),
                     "keeps_best": True},
        "steps": {"initial": _text(steps.get("initial"), '"steps" "initial"'),
                  "rule": _text(steps.get("rule"), '"steps" "rule"'),
                  "bounded": _text(steps.get("bounded"), '"steps" "bounded"'), "gap_based": gap_based},
        "stop": stops, "claims": claims,
        "argument": _text(data.get("argument"), '"argument"', required=bool(claims)),
        "removed": [],
    }
    proposal["proof"] = proof_status(proposal)
    return proposal


def proof_status(proposal: dict) -> str:
    """"claimed" while a claim awaits review and the tiny-case checks; else "proved" when a proved claim remains; else
    the status of the latest removal ("rejected", "refuted", "guidance"); else "guidance" (no bound is claimed)."""
    claims = proposal.get("claims") or []
    if any(c.get("status") == "claimed" for c in claims):
        return "claimed"
    if any(c.get("status") == "proved" for c in claims):
        return "proved"
    removed = proposal.get("removed") or []
    return removed[-1].get("status", "rejected") if removed else "guidance"


def proposal_digest(proposal: dict) -> str:
    """Full SHA-256 of a proposal's canonical JSON (its version included)."""
    return hashlib.sha256(json.dumps(proposal, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def remove_claims(proposal: dict, status: str, why: str, *, ids=None) -> dict:
    """A new version of `proposal` without the claims `ids` (default: every claim that is not "proved"): each removed
    claim is listed under "removed" with `status` ("rejected" by C4, "refuted" by a tiny-case check, "guidance": it
    rests on inexact values and is not a bound) and the reason, so no later variant can carry it. A pruning or
    optimality claim goes with the last bound it rests on."""
    if status not in ("rejected", "refuted", "guidance"):
        raise ValueError('claims are removed as "rejected", "refuted" or "guidance" (not a bound)')
    out = json.loads(json.dumps(proposal))
    chosen = set(ids) if ids is not None else {c["id"] for c in out.get("claims") or [] if c.get("status") != "proved"}
    right = "lower-bound" if out.get("sense") == "minimize" else "upper-bound"
    if any(c["kind"] == right and c["id"] in chosen for c in out.get("claims") or []):
        chosen |= {c["id"] for c in out.get("claims") or [] if c["kind"] in ("pruning", "optimality")
                   and not any(b["kind"] == right and b["id"] not in chosen for b in out["claims"])}
    keep, gone = [], []
    for claim in out.get("claims") or []:
        (gone if claim["id"] in chosen else keep).append(claim)
    if not gone:
        return out
    out["claims"] = keep
    out["removed"] = list(out.get("removed") or []) + [
        {"id": c["id"], "kind": c["kind"], "statement": c["statement"], "status": status, "why": why[:600]} for c in gone]
    out["version"] = int(out.get("version") or 1) + 1
    out["proof"] = proof_status(out)
    return out


def mark_proved(proposal: dict, *, ids=None) -> dict:
    """A new version whose claims `ids` (default: every "claimed" one) are "proved" (after a sound C4 review and valid
    tiny-case checks)."""
    out = json.loads(json.dumps(proposal))
    changed = False
    for claim in out.get("claims") or []:
        if claim.get("status") == "claimed" and (ids is None or claim["id"] in ids):
            claim["status"] = "proved"
            changed = True
    if changed:
        out["version"] = int(out.get("version") or 1) + 1
    out["proof"] = proof_status(out)
    return out


def claims_allowed(proposal: dict) -> list[dict]:
    """The claims a solver may act on (pruning, early stop, a gap-based step): proved ones only."""
    return [c for c in proposal.get("claims") or [] if c.get("status") == "proved"]


def render(proposal: dict, texts: dict[str, str] | None = None) -> str:
    """The proposal as prompt text (requirement ids with their text where known)."""
    texts = texts or {}
    lines = [f"Decomposition proposal v{proposal.get('version')} (sha256 {proposal_digest(proposal)[:12]}); objective "
             f"sense {proposal.get('sense')}; proof status {proposal.get('proof')}",
             "Relaxed (coupling) constraints, normalized for minimization:"]
    for row in proposal.get("coupling") or []:
        rid = row["requirement"]
        lines.append(f"- {rid}{' ' + texts[rid] if rid in texts else ''}: {row['expression']} ({row['orientation']}; "
                     f"{row['normal_form']}; multiplier {row['multiplier']})")
    lines += [f"Retained in X: {', '.join(proposal.get('retained') or []) or '(none)'}",
              f"Feasible set X: {proposal.get('feasible_set')}", "Subproblems:"]
    lines += [f"- {s['name']} (by {s['decomposes_by'] or '?'}): {s['method']}; accuracy {s['accuracy']}; pool {s['pool']}"
              for s in proposal.get("subproblems") or []]
    rec, steps = proposal.get("recovery") or {}, proposal.get("steps") or {}
    lines += [f"Recovery ({', '.join(rec.get('algorithm') or [])}): {rec.get('description')}; the best validated "
              "answer is kept when recovery fails",
              f"Steps: initial {steps.get('initial')}; rule {steps.get('rule')}; bounded {steps.get('bounded')}; "
              f"gap-based {'yes' if steps.get('gap_based') else 'no'}",
              f"Stop: {', '.join(proposal.get('stop') or [])}"]
    for claim in proposal.get("claims") or []:
        lines.append(f"Claim {claim['id']} ({claim['kind']}, {claim['status']}): {claim['statement']}"
                     + (f" [{claim.get('why')}]" if claim.get("why") else ""))
    for claim in proposal.get("removed") or []:
        lines.append(f"REMOVED claim {claim['id']} ({claim['kind']}, {claim['status']}): {claim['statement']} -- "
                     f"{claim['why']}")
    if proposal.get("argument"):
        lines.append(f"Argument: {proposal['argument']}")
    return "\n".join(lines)


# ------------------------------------------------------------------------- 6. model-facing templates
# Bound by the frozen protocol through fora.strategy.templates() (fora.strategy.TEMPLATES includes TEMPLATES below).

A4_SYSTEM = (
    "You are A4, the operations-research researcher of a solver team. You propose a Lagrangian decomposition for an "
    "existing solver: which coupling constraints to price, the subproblems that remain, the multiplier updates, the "
    "recovery of a fully feasible answer and the status of any bound you claim. You never write the solver: A2 "
    "integrates an approved proposal. Correctness of every claim comes first: a value you cannot prove is guidance.")

PROPOSAL_FORMAT = """# Task: a decomposition proposal
Propose a Lagrangian decomposition for the solver above. Price only coupling constraints that A1 identified \
({coupling}); keep every other constraint in the subproblems' feasible set X. The objective is to {direction}: state \
everything in that sense. The framework normalizes for minimization (a maximization objective is negated): a <= \
constraint becomes g(x) = a.x - b <= 0 and a >= constraint g(x) = b - a.x <= 0, each with a NONNEGATIVE multiplier; an \
equality becomes h(x) = a.x - b = 0 with a FREE multiplier (either sign). Prices start from a finite vector; every step \
is bounded and scaled; the loop stops on the deadline and on any invalid numeric state.
A value from a subproblem that is not solved exactly over its full domain (a restricted pool, a heuristic, a solve \
interrupted by the time limit) is NOT a bound: it is guidance only. Claim a bound only from exact subproblem optima or \
an independent argument, in the correct direction ({bound}s for this problem), with every constant (the -sum of price \
x right-hand side) and the full domain. A pruning rule, an early stop or a gap-based step needs a proved bound. A price \
never becomes a hard constraint.

Reply with one ```json block:
{"sense": "{direction}",
 "coupling": [{"requirement": "R<k>", "orientation": "<=" | ">=" | "==", "expression": "the constraint as priced", \
"multiplier": "nonnegative" | "free"}],
 "retained": ["every other constraint requirement id: kept in X"],
 "feasible_set": "the retained feasible set X: what each subproblem may choose",
 "subproblems": [{"name": "...", "decomposes_by": "the entity (one block per ...)", "method": "how it is solved", \
"accuracy": "exact" | "approximate" | "heuristic", "pool": "full" | "restricted"}],
 "recovery": {"algorithm": ["repair" | "reroute" | "reject" | "reassign" | "restricted-master", ...], "description": \
"how a relaxed solution becomes an answer that satisfies every original hard constraint", "keeps_best": true},
 "steps": {"initial": "the finite starting prices", "rule": "the multiplier update", "bounded": "how each step is \
bounded and scaled", "gap_based": false},
 "stop": ["time", "numeric", "stagnation", "zero-residual", "iterations"],
 "claims": [{"kind": "lower-bound" | "upper-bound" | "pruning" | "optimality", "statement": "...", "basis": \
"exact-subproblems" | "independent", "justification": "required for an independent basis"}],
 "argument": "the mathematical argument for every claim: weak duality, signs, constants, domain"}
Optionally add ONE ```python block, the model program for the framework's checks on tiny instances: \
relaxation_model(instance) returns {"model": the problem as a MIP in export_model's shape ({"sense", "objective", \
"constant", "variables": {name: [lb, ub, "B" | "I" | "C"]}, "constraints": [[{name: coef}, lo, hi], ...]}), \
"relaxed": [the coupling rows' indices], "requirements": {row index: requirement id}}; claimed_bound(instance, prices) \
returns the bound your solver would claim at prices {row index: value}. Standard library only. The framework \
enumerates the model exactly on tiny instances with independently proven optima: a bound claim without a model program \
is removed (guidance only), and so is a claim the checks refute."""

A2_RULES = """Rules for integrating a decomposition (the approved proposal above):
- The proposal is guidance: a price, a relaxed solution or a subproblem's choice is never a hard constraint and never \
a reason to discard a legal decision. The relaxed solution is never output.
- Recover with the proposal's algorithm into an answer that satisfies every original hard constraint; validate it \
completely and recompute the objective before keeping it; keep the independently validated best answer when recovery \
fails.
- Only the proposal's PROVED claims may prune, stop early or drive a gap-based step. A REMOVED claim and any value \
from an approximate, restricted or interrupted subproblem are never bounds: never prune or claim optimality from them.
- Start the prices from a finite vector; bound and scale every step; stop on the deadline, stagnation, zero residual \
and any invalid numeric state (NaN, infinity), keeping the best validated answer.
- Standard library and the allowed packages only: never import fora. Keep the start clock, input parsing, the \
complete validation, the objective recomputation and the output OUTSIDE the EVOLVE-BLOCKs; put the tunable parts (step \
sizes, iteration counts, pool sizes, recovery order) inside them."""

REVIEW_TASK = """# Task: checkpoint C4, a decomposition proposal (its mathematics only)
Judge the proposal above against the formulation and the statement. (1) Guidance: are the priced constraints coupling \
constraints of this problem, is every other constraint kept in X, are the orientations and the multipliers' signs \
right after normalization for minimization (a maximization negated), and does the recovery return to an answer that \
satisfies every original hard constraint while keeping the best validated one? (2) Claims: does the argument PROVE \
each remaining bound, pruning or optimality claim from exact subproblem optima (or an independent justification), with \
every constant and the full domain, in the correct direction? A value from an approximate, restricted or interrupted \
subproblem is not a bound. The tiny-case checks are evidence about those instances only, never a proof.

Reply with one ```json block and nothing else:
{"guidance": "acceptable" | "defective",
 "verdict": "sound" | "flawed" | "incomplete" | "none",
 "assumptions": ["<assumption the argument relies on>"],
 "covered": true | false,
 "gaps": ["<missing step or unjustified claim>"],
 "counterexample": "<an instance or point that contradicts a claim, or null>",
 "feedback": "<the action for A4>"}
"verdict" judges the claims ("none" only when there is no claim): "sound" requires a complete proof, covered=true \
and no gaps. "defective" guidance rejects the whole proposal; claims that are not proved are removed before any \
variant competes."""

C3_CHECK = """The candidate integrates an approved A4 decomposition (its approved version is summarized above; A5 \
reviewed its mathematics at C4). Check the integration in the code: a price, a relaxed solution or a subproblem's choice \
never becomes a hard constraint or a reason to drop a legal decision; only the proposal's PROVED claims prune, stop \
early or drive a gap-based step, and no REMOVED claim appears in the code's logic; every kept answer is validated \
against every original hard constraint with the objective recomputed, and the best validated answer survives a failed \
recovery; the prices start finite, every step is bounded and the loop stops on the deadline and on any invalid numeric \
state. A violation is a defect of the integration (owner A2)."""

TEMPLATES = {"a4_system": A4_SYSTEM, "a4_proposal": PROPOSAL_FORMAT, "a2_integration": A2_RULES,
             "a5_review": REVIEW_TASK, "a5_candidate": C3_CHECK}


def c3_section(bound: dict) -> str:
    """A5's C3 section for a candidate that integrates a decomposition (its metrics["decomposition"]); "" otherwise."""
    if not isinstance(bound, dict) or not bound.get("sha256"):
        return ""
    summary = {k: bound.get(k) for k in ("sha256", "version", "proof", "claims", "removed", "review")}
    return "# Decomposition integrated by this candidate (plan task 12)\n" + json.dumps(summary) + "\n" + C3_CHECK


def proposal_prompt(direction: str, coupling) -> str:
    """PROPOSAL_FORMAT for a problem's sense and the plan's coupling ids."""
    bound = "lower bound" if str(direction).lower() == "minimize" else "upper bound"
    return (PROPOSAL_FORMAT.replace("{coupling}", ", ".join(coupling) or "none named")
            .replace("{direction}", str(direction).lower()).replace("{bound}", bound))
