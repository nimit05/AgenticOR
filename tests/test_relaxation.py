"""Plan task 12: Lagrangian relaxation and recovery. The offline bound checker and the reference price loop
(fora.relaxation), and the hand-written reference arc-pricing solver for unsplittable multicommodity flow
(tests/fixtures/relaxation, a test asset). Offline: no model, no network; tiny instances whose optima are enumerated
independently.

    starter/.venv/bin/python -B -m unittest tests.test_relaxation -v

Acceptance (plan task 12): dual bound <= optimum <= feasible cost for minimization and the reverse for maximization,
with equality prices of either sign, unreachable paths, capacity overload, zero residual, a restricted pool, an
interrupted subproblem, a numerical error and an infeasible relaxed solution; every reported bound valid within
fora.relaxation.TOLERANCE; only a validated original solution can win.
"""

import hashlib
import importlib.util
import itertools
import json
import math
import runpy
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import coordinator, engine, llm, problem, relaxation as R, safety, strategy
from fora.agents import a2_programmer as a2
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.types import OK, PASS, REVISE, Candidate, Case, Finding, Formulation, Kit, Method, Requirement, Review
from tests.support import FIXTURES, ROOT, Script, algo_python, as_json, make_ctx
from tests.test_a1a2_samples import a2_reply

HERE = FIXTURES / "relaxation"
UMCF = FIXTURES / "problems" / "toyumcf"
MODEL = runpy.run_path(str(HERE / "umcf_model.py"))
CHECKER = runpy.run_path(str(UMCF / "checker" / "feasibility_check.py"))


def instance(name: str) -> dict:
    return json.loads((UMCF / "instances" / f"{name}.json").read_text())


def declared(name: str) -> tuple[dict, R.Normalized]:
    data = MODEL["relaxation_model"](instance(name))
    return data, R.normalize(data["model"], data["relaxed"], requirements=data["requirements"])


_LOADED = [0]


def solver_namespace():
    """A fresh module of the reference solver (its constants may be changed per test: runpy would return a copy)."""
    _LOADED[0] += 1
    spec = importlib.util.spec_from_file_location(f"umcf_reference_{_LOADED[0]}", HERE / "umcf_lagrangian.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Set partitioning: cover elements 0, 1, 2 exactly once (equality rows, relaxed) with columns of given cost.
COLUMNS = {"a": ({0, 1}, 3.0), "b": ({1, 2}, 2.0), "c": ({0}, 2.0), "d": ({2}, 1.5), "e": ({1}, 1.0)}


def partitioning(sense: str = "minimize", constant: float = 0.5) -> dict:
    return {"sense": sense, "objective": {f"y[{c}]": cost for c, (_s, cost) in COLUMNS.items()}, "constant": constant,
            "variables": {f"y[{c}]": [0, 1, "B"] for c in COLUMNS},
            "constraints": [[{f"y[{c}]": 1.0 for c, (s, _) in COLUMNS.items() if e in s}, 1, 1] for e in range(3)]}


def brute_partitioning(sense: str = "minimize", constant: float = 0.5) -> float:
    """The optimum by direct enumeration of column subsets (independent of fora.relaxation)."""
    best = None
    for chosen in itertools.product((0, 1), repeat=len(COLUMNS)):
        cover = [0, 0, 0]
        for flag, (cells, _cost) in zip(chosen, COLUMNS.values()):
            for e in cells:
                cover[e] += flag
        if cover == [1, 1, 1]:
            value = constant + sum(flag * cost for flag, (_s, cost) in zip(chosen, COLUMNS.values()))
            if best is None or (value < best if sense == "minimize" else value > best):
                best = value
    return best


ITEMS = [(4, 7.0), (3, 5.0), (2, 3.0), (5, 8.0)]  # (weight, value)


def knapsack(capacity: int = 7) -> dict:
    """A maximization: choose items within the capacity (relaxed row 0) and at most 3 items (kept in X)."""
    names = [f"x[{i}]" for i in range(len(ITEMS))]
    return {"sense": "maximize", "objective": {n: v for n, (_w, v) in zip(names, ITEMS)},
            "variables": {n: [0, 1, "B"] for n in names},
            "constraints": [[{n: float(w) for n, (w, _v) in zip(names, ITEMS)}, None, capacity],
                            [{n: 1.0 for n in names}, None, 3]]}


def brute_knapsack(capacity: int = 7) -> float:
    return max(sum(v for f, (_w, v) in zip(chosen, ITEMS) if f) for chosen in itertools.product((0, 1), repeat=4)
               if sum(w for f, (w, _v) in zip(chosen, ITEMS) if f) <= capacity and sum(chosen) <= 3)


class FakeClock:
    def __init__(self, tick: float = 1.0):
        self.now, self.tick = 0.0, tick

    def __call__(self) -> float:
        self.now += self.tick
        return self.now


# ------------------------------------------------------------------------------------ the bound checker


class SignConventionTest(unittest.TestCase):
    def test_rows_normalize_to_g_at_most_zero_and_h_equal_zero_with_their_multiplier_domains(self):
        model = {"sense": "minimize", "objective": {"a": 1, "b": 2}, "variables": {"a": [0, 2, "I"], "b": [0, 2, "I"]},
                 "constraints": [[{"a": 1, "b": 1}, None, 3], [{"a": 1, "b": -1}, 1, None], [{"a": 2}, 2, 2],
                                 [{"a": 1}, 0, 2]]}
        norm = R.normalize(model, [0, 1, 2])
        rows = {r.index: r for r in norm.relaxed}
        self.assertEqual((rows[0].kind, rows[0].orientation, rows[0].coefs, rows[0].rhs), ("g", "<=", {0: 1, 1: 1}, 3))
        self.assertEqual((rows[1].kind, rows[1].orientation, rows[1].coefs, rows[1].rhs), ("g", ">=", {0: -1, 1: 1}, -1))
        self.assertEqual((rows[2].kind, rows[2].domain, rows[2].rhs), ("h", "free", 2))
        self.assertEqual((rows[0].domain, rows[1].domain), ("nonnegative", "nonnegative"))
        self.assertEqual(len(norm.retained), 1)  # every other row stays in X
        self.assertEqual(R.prices_of(norm, {2: -4.0, 0: 1.0}), [1.0, 0.0, -4.0])  # an equality price of either sign
        with self.assertRaises(R.RelaxationError) as caught:
            R.prices_of(norm, {1: -0.5})
        self.assertIn("nonnegative", str(caught.exception))
        for bad in ({0: math.nan}, {0: math.inf}, {3: 1.0}):
            with self.assertRaises(R.RelaxationError):
                R.prices_of(norm, bad)
        with self.assertRaises(R.RelaxationError) as caught:
            R.normalize(model, [3])  # a range row is ambiguous: declare it as two rows
        self.assertIn("two rows", str(caught.exception))

    def test_a_maximization_is_negated_and_its_bounds_converted_back(self):
        model = knapsack()
        norm = R.normalize(model, [0])
        self.assertEqual((norm.sign, norm.bound_kind()), (-1.0, "upper"))
        self.assertEqual(norm.objective[0], -7.0)  # minimization form
        best = R.optimum(norm)
        self.assertEqual(best.value, brute_knapsack())  # converted back to the original sense
        for price in (0.0, 0.5, 1.4, 1.6, 3.0):
            found = R.dual(norm, {0: price})
            self.assertTrue(R.at_most(best.value, found.bound(norm)), (price, found.bound(norm)))  # an UPPER bound
        result = R.check(model, [0], prices=[{0: p} for p in (0.0, 1.5, 2.5)], optimum_value=brute_knapsack(),
                         feasible_point={"x[0]": 1, "x[1]": 1})
        self.assertEqual((result["status"], result["bound"], result["feasible"]), ("valid", "upper", 12.0))
        loop = R.price_loop(norm, iterations=100, stagnation=30)  # the best VALID bound kept: the smallest upper bound
        exact = [h["value"] for h in loop["history"] if h["exact"]]
        self.assertEqual(loop["bound"], -max(exact))
        self.assertTrue(R.at_most(best.value, loop["bound"]))
        # a claimed upper bound below the exact dual value at its prices is no bound (the reversed ordering)
        exact = R.dual(norm, {0: 1.5}).bound(norm)
        bad = R.check(model, [0], prices=[{0: 1.5}], claimed=[({0: 1.5}, exact - 1.0)])
        self.assertEqual(bad["status"], "refuted")
        self.assertIn("beyond the exact dual value", bad["why"])


class DualBoundTest(unittest.TestCase):
    def assertOrdered(self, result: dict):
        self.assertEqual(result["status"], "valid", result["why"])
        for row in result["duals"]:
            self.assertTrue(R.at_most(row["bound"], result["optimum"]), row)

    def test_equality_prices_of_either_sign_give_lower_bounds(self):
        model = partitioning()
        opt = brute_partitioning()
        norm = R.normalize(model, [0, 1, 2])
        self.assertEqual([r.kind for r in norm.relaxed], ["h", "h", "h"])
        self.assertEqual(R.optimum(norm).value, opt)
        prices = [{0: 1.0, 1: -1.0, 2: 2.0}, {0: -3.0, 1: 2.0, 2: 0.5}, {0: 5.0, 1: 5.0, 2: 5.0},
                  {0: -2.0, 1: -2.0, 2: -2.0}]
        self.assertOrdered(R.check(model, [0, 1, 2], prices=prices, optimum_value=opt,
                                   feasible_point={"y[b]": 1, "y[c]": 1}))
        loop = R.price_loop(norm, iterations=200, stagnation=50)
        self.assertEqual(loop["stop"], "zero-residual")
        self.assertTrue(R.at_most(loop["bound"], opt) and R.at_most(opt, loop["bound"]), loop["bound"])
        # the same for a maximization: the dual is an upper bound
        best = brute_partitioning("maximize")
        self.assertEqual(R.check(partitioning("maximize"), [0, 1, 2], prices=prices, optimum_value=best)["status"],
                         "valid")

    def test_a_missing_constant_or_a_wrong_orientation_is_refuted(self):
        model = partitioning()
        norm = R.normalize(model, [0, 1, 2])
        p = {0: 1.0, 1: -1.0, 2: 2.0}
        exact = R.dual(norm, p).value
        missing = exact + sum(p.values())  # the claim forgot -sum(price x rhs)
        result = R.check(model, [0, 1, 2], prices=[p], claimed=[(p, missing)])
        self.assertEqual(result["status"], "refuted")
        self.assertIn("missing constant", result["why"])
        data, _ = declared("tiny_instance")
        wrong = R.check(data["model"], data["relaxed"], requirements=data["requirements"], orientation={"R2": ">="})
        self.assertEqual(wrong["status"], "refuted")
        self.assertIn("sign of its multiplier", wrong["why"])

    def test_a_model_that_is_not_the_problem_is_refuted_against_an_independent_optimum(self):
        data, _ = declared("tiny_instance")
        model = json.loads(json.dumps(data["model"]))
        model["constant"] = 2.0  # a wrong constant: its own optimum is no longer the problem's
        result = R.check(model, data["relaxed"], optimum_value=9.0)
        self.assertEqual(result["status"], "refuted")
        self.assertIn("independently proven optimum", result["why"])

    def test_an_unreachable_commodity_contributes_its_rejection_and_without_rejection_X_is_empty(self):
        data, norm = declared("tiny_instance")
        block = next(b for b in norm.blocks if any(norm.names[i] == "r[4]" for i in b))
        points = R._block_points(norm, block)  # no path from node 5: rejection is the block's only point in X
        self.assertEqual([dict(zip((norm.names[i] for i in block), p)) for p in points],
                         [{norm.names[i]: (1 if norm.names[i] == "r[4]" else 0) for i in block}])
        found = R.dual(norm, None)
        self.assertEqual(found.x[norm.names.index("r[4]")], 1)
        self.assertOrdered(R.check(data["model"], data["relaxed"], requirements=data["requirements"],
                                   optimum_value=9.0))
        forced = json.loads(json.dumps(data["model"]))
        forced["variables"]["r[4]"] = [0, 0, "B"]  # rejection forbidden: the unreachable commodity makes X empty
        norm2 = R.normalize(forced, data["relaxed"])
        self.assertEqual(R.dual(norm2).value, math.inf)
        self.assertIsNone(R.optimum(norm2).value)
        self.assertEqual(R.price_loop(norm2)["stop"], "infeasible")
        self.assertIsNone(R.price_loop(norm2)["bound"])

    def test_capacity_overload_raises_the_prices_of_the_overloaded_arcs_only(self):
        data, norm = declared("tiny_instance")
        relaxed = R.dual(norm, None)
        overloaded = [row.index for row, r in zip(norm.relaxed, R.residuals(norm, relaxed.x)) if r > 0]
        self.assertTrue(overloaded)
        self.assertIn("is violated", R.feasible(norm, relaxed.x))  # the relaxed solution is not a feasible answer
        two = R.price_loop(norm, iterations=2, stagnation=5)
        step = two["history"][0]["step"]
        self.assertGreater(step, 0)
        after = {row.index: max(0.0, step * r) for row, r in zip(norm.relaxed, R.residuals(norm, relaxed.x))}
        self.assertEqual(sorted(k for k, v in after.items() if v > 0), sorted(overloaded))  # only overloaded arcs
        self.assertTrue(all(R.at_most(row["value"], 9.0) for row in two["history"]))

    def test_zero_residual_stops_at_the_optimum(self):
        _data, norm = declared("tiny_instance")
        loop = R.price_loop(norm, iterations=500, stagnation=100)
        self.assertEqual(loop["stop"], "zero-residual")
        self.assertTrue(R.at_most(loop["bound"], 9.0) and R.at_most(9.0, loop["bound"]), loop["bound"])
        # already complementary at zero prices: the loop stops at once
        easy = {"sense": "minimize", "objective": {"x": 1.0}, "variables": {"x": [0, 3, "I"]},
                "constraints": [[{"x": 1.0}, None, 5]]}
        stop = R.price_loop(R.normalize(easy, [0]))
        self.assertEqual((stop["stop"], len(stop["history"]), stop["bound"]), ("zero-residual", 1, 0.0))

    def test_a_restricted_pool_is_not_a_bound(self):
        data, norm = declared("small_instance")
        prices = {int(k): v for k, v in R.price_loop(norm, iterations=200, stagnation=60)["prices"].items()}
        inst = instance("small_instance")
        exact = R.dual(norm, prices).value
        self.assertTrue(R.at_most(MODEL["claimed_bound"](inst, prices), exact)
                        and R.at_most(exact, MODEL["claimed_bound"](inst, prices)))  # the exact formula matches d
        pooled = MODEL["pool_bound"](inst, prices)
        self.assertGreater(pooled, exact + R.slack(exact))
        self.assertLess(pooled, 16.0)  # below the optimum here: still not a bound
        result = R.check(data["model"], data["relaxed"], prices=[prices],
                         claimed=[(prices, pooled), (prices, MODEL["claimed_bound"](inst, prices))], optimum_value=16.0)
        self.assertEqual(result["status"], "refuted")
        self.assertEqual([c["valid"] for c in result["claims"]], [False, True])
        self.assertIn("not a bound", result["why"])
        # the price loop with a pool oracle (not exact): guidance only, never a bound
        restricted = R.price_loop(norm, oracle=lambda n, p: R.Dual(R.dual(n, p).value + 1.0, R.dual(n, p).x,
                                                                  exact=False), iterations=10)
        self.assertIsNone(restricted["bound"])
        self.assertEqual((restricted["valid_iterations"], restricted["guidance_iterations"]), (0, 10))

    def test_an_interrupted_subproblem_is_guidance_only(self):
        _data, norm = declared("tiny_instance")
        seen = []

        def interrupted(n, p):
            found = R.dual(n, p)
            seen.append(found.value)
            if len(seen) % 2 == 0:  # every second solve stopped early: its value overestimates d
                return R.Dual(found.value + 5.0, found.x, exact=False)
            return found

        loop = R.price_loop(norm, oracle=interrupted, iterations=12, stagnation=100)
        exact_values = [v for k, v in enumerate(seen) if k % 2 == 0]
        self.assertEqual(loop["bound"], max(exact_values))
        self.assertGreater(loop["guidance_iterations"], 0)
        self.assertTrue(R.at_most(loop["bound"], 9.0))

    def test_a_numerical_error_stops_the_loop_and_keeps_the_best_valid_bound(self):
        _data, norm = declared("small_instance")
        calls = []

        def broken(n, p):
            calls.append(1)
            if len(calls) == 4:
                return R.Dual(math.nan, R.dual(n, p).x)
            return R.dual(n, p)

        loop = R.price_loop(norm, oracle=broken, iterations=50)
        self.assertEqual(loop["stop"], "numeric")
        self.assertEqual(loop["valid_iterations"], 3)
        self.assertIsNotNone(loop["bound"])
        self.assertTrue(R.at_most(loop["bound"], 16.0))
        start = R.price_loop(norm, prices=[math.inf] + [0.0] * (len(norm.relaxed) - 1))
        self.assertEqual((start["stop"], start["bound"]), ("numeric", None))  # never starts from a non-finite price
        data, _norm = declared("small_instance")
        self.assertEqual(R.check(data["model"], data["relaxed"], prices=[{data["relaxed"][0]: math.nan}])["status"],
                         "unchecked")

    def test_an_infeasible_relaxed_solution_is_not_a_feasible_cost(self):
        data, norm = declared("tiny_instance")
        relaxed = R.dual(norm, None).x
        point = {name: value for name, value in zip(norm.names, relaxed)}
        result = R.check(data["model"], data["relaxed"], feasible_point=point)
        self.assertEqual(result["status"], "refuted")
        self.assertIn("not a feasible cost", result["why"])
        self.assertIsNone(result["feasible"])
        # a validated original answer (the reference solver's) orders as dual <= optimum <= feasible cost
        solution, _trace = solver_namespace().run(instance("tiny_instance"), time.monotonic() + 5)
        self.assertEqual(CHECKER["check"](instance("tiny_instance"), solution), ([], 9.0))
        good = R.check(data["model"], data["relaxed"], requirements=data["requirements"], optimum_value=9.0,
                       feasible_point=MODEL["to_variables"](instance("tiny_instance"), solution),
                       orientation={"R2": "<="})
        self.assertOrdered(good)
        self.assertEqual(good["feasible"], 9.0)

    def test_an_enumeration_too_large_is_unchecked_never_valid(self):
        names = [f"z{i}" for i in range(20)]
        model = {"sense": "minimize", "objective": {n: 1.0 for n in names},
                 "variables": {n: [0, 1, "B"] for n in names},
                 "constraints": [[{n: 1.0 for n in names}, 1, None], [{names[0]: 1.0}, None, 1]]}
        result = R.check(model, [1])
        self.assertEqual(result["status"], "unchecked")
        self.assertIn("TooLarge", result["why"])
        continuous = {"sense": "minimize", "objective": {"x": 1}, "variables": {"x": [0, 1, "C"]}, "constraints": []}
        self.assertEqual(R.check(continuous, [])["status"], "unchecked")


class PriceLoopTest(unittest.TestCase):
    def test_the_step_is_bounded_and_scaled_and_gap_based_only_with_a_verified_objective_and_a_valid_bound(self):
        _data, norm = declared("small_instance")
        loop = R.price_loop(norm, iterations=30, step0=2.0, max_step=1.5, stagnation=100)
        self.assertEqual(loop["step_rule"], "bounded scaled")
        for k, row in enumerate(loop["history"]):
            self.assertAlmostEqual(row["step"], min(1.5, 2.0 / (1 + k)) / max(1.0, row["residual"]))
        gap = R.price_loop(norm, iterations=30, verified=16.0, stagnation=100)
        self.assertIn("gap-based", gap["step_rule"])
        self.assertTrue(all(row["step"] <= 10.0 for row in gap["history"]))
        self.assertTrue(R.at_most(gap["bound"], 16.0))
        # without a valid bound (every solve inexact) the gap-based step is never used
        inexact = R.price_loop(norm, oracle=lambda n, p: R.Dual(R.dual(n, p).value, R.dual(n, p).x, exact=False),
                               iterations=5, verified=16.0)
        self.assertEqual(inexact["step_rule"], "bounded scaled")

    def test_time_and_stagnation_stop_the_loop(self):
        _data, norm = declared("small_instance")
        timed = R.price_loop(norm, iterations=1000, seconds=3.0, clock=FakeClock(1.0))
        self.assertEqual(timed["stop"], "time")
        self.assertLessEqual(len(timed["history"]), 3)
        flat = R.price_loop(norm, oracle=lambda n, p: R.Dual(1.0, R.dual(n, p).x), iterations=1000, stagnation=4)
        self.assertEqual((flat["stop"], len(flat["history"])), ("stagnation", 5))


# ------------------------------------------------------------------------- the reference solver (fixture)


class ReferenceSolverTest(unittest.TestCase):
    """tests/fixtures/relaxation/umcf_lagrangian.py: a hand-written test asset, run like a generated solver body."""

    CODE = (HERE / "umcf_lagrangian.py").read_text()
    OPTIMA = {"tiny_instance": 9.0, "small_instance": 16.0}

    def test_the_optima_are_enumerated_independently(self):
        for name, value in self.OPTIMA.items():
            _data, norm = declared(name)
            self.assertEqual(R.optimum(norm).value, value)

    def test_it_passes_the_safety_allowlist_never_imports_fora_and_runs_in_the_algorithm_runtime(self):
        safety.check(self.CODE)
        self.assertNotIn("fora", safety.imports(self.CODE))
        with self.assertRaises(safety.Unsafe):
            safety.check("import fora.relaxation\n" + self.CODE)
        toy = problem.load(UMCF)
        report = engine.evaluate(engine.compose(self.CODE), list(toy.public), slug=toy.slug, python=algo_python(),
                                 checker=toy.checker)
        self.assertTrue(report.all_ok(), report.summary())
        self.assertEqual(report.objectives(), self.OPTIMA)

    def test_the_price_loop_restores_capacity_and_reports_only_valid_bounds(self):
        for name, opt in self.OPTIMA.items():
            with self.subTest(name):
                solution, trace = solver_namespace().run(instance(name), time.monotonic() + 5)
                self.assertEqual(CHECKER["check"](instance(name), solution), ([], opt))
                self.assertTrue(trace["overloaded"])  # zero prices overload shared arcs
                self.assertGreater(trace["valid"], 0)
                self.assertTrue(R.at_most(trace["bound"], opt), (trace["bound"], opt))  # dual <= optimum
                self.assertTrue(R.at_most(opt, solution["objective_value"]))  # optimum <= feasible cost
                self.assertGreater(trace["recovery"]["pool"], 0)
        _s, tiny = solver_namespace().run(instance("tiny_instance"), time.monotonic() + 5)
        self.assertEqual((tiny["stop"], tiny["kept"]), ("zero-residual", "recovery"))
        self.assertGreater(tiny["recovery"]["reject"], 0)  # the unreachable commodity, among others, is rejected
        _s, small = solver_namespace().run(instance("small_instance"), time.monotonic() + 5)
        self.assertEqual(small["kept"], "restricted master")
        self.assertTrue(small["master"]["complete_for_pool"])
        self.assertLess(small["bound"], 16.0)  # a duality gap remains: no optimality claim from the bound

    def test_an_empty_pool_restores_capacity_by_rerouting(self):
        ns = solver_namespace()
        ns.POOL_LIMIT = 0
        solution, trace = ns.run(instance("tiny_instance"), time.monotonic() + 5)
        self.assertGreater(trace["recovery"]["reroute"], 0)
        self.assertEqual(CHECKER["check"](instance("tiny_instance"), solution)[0], [])

    def test_an_interrupted_subproblem_gives_no_bound_and_the_answer_stays_validated(self):
        ns = solver_namespace()
        real = ns._shortest

        def interrupted(data, k, weight, allowed, deadline, clock):
            if k == 0:  # commodity 0's Dijkstra never completes in time
                return None, None
            return real(data, k, weight, allowed, deadline, clock)

        solution, trace = ns.run(instance("tiny_instance"), time.monotonic() + 5, shortest=interrupted)
        self.assertIsNone(trace["bound"])
        self.assertEqual(trace["valid"], 0)
        self.assertGreater(trace["guidance"], 0)
        self.assertEqual(CHECKER["check"](instance("tiny_instance"), solution)[0], [])

    def test_only_a_validated_original_solution_is_kept(self):
        ns = solver_namespace()

        def relaxed_only(data, prices, pools, deadline, clock, shortest):  # a broken recovery: the relaxed routes
            routes = {k: (pools[k][0] if pools[k] else None) for k in range(len(data.comms))}
            return routes, {"pool": len(routes), "reroute": 0, "reject": 0}

        ns.MASTER_NODES = 0  # no restricted master either
        solution, trace = ns.run(instance("tiny_instance"), time.monotonic() + 5, recover=relaxed_only)
        self.assertIsNone(trace["recovered"])  # the overloaded relaxed routes fail validation
        self.assertEqual(trace["kept"], "rejection")
        self.assertEqual(CHECKER["check"](instance("tiny_instance"), solution)[0], [])
        self.assertTrue(all(row["rejected"] for row in solution["commodities"]))

    def test_an_exception_in_the_price_loop_keeps_the_validated_answer(self):
        def boom(*args):
            raise ValueError("numeric failure")

        solution, trace = solver_namespace().run(instance("small_instance"), time.monotonic() + 5, shortest=boom)
        self.assertIn("numeric failure", trace["error"])
        self.assertEqual(CHECKER["check"](instance("small_instance"), solution)[0], [])


# ------------------------------------------------------------------------------------- the A4 proposal

KINDS = {"R1": "constraint", "R2": "constraint", "R3": "objective", "R4": "output"}
UMCF_REQUIREMENTS = [Requirement("R1", "route each commodity unsplit on one path from origin to destination, or reject "
                                       "it", "constraint"),
                     Requirement("R2", "the total demand on an arc is at most its capacity", "constraint"),
                     Requirement("R3", "minimize the total rejection and routing cost", "objective"),
                     Requirement("R4", "one row per commodity with its path arcs", "output")]
# A non-MIP parent with safe edit boundaries: rejects every commodity (feasible, the worst answer).
PARENT = """import time
_START = time.monotonic()

# EVOLVE-BLOCK-START
ORDER = 0
# EVOLVE-BLOCK-END


def solve(instance, time_limit_s):
    commodities = instance["commodities"]["commodity_list"]
    rows = [{"commodity_id": c["commodity_id"], "rejected": True, "path_arcs": []} for c in commodities]
    return {"objective_value": float(sum(c["artificial_arc_cost"] * c["demand"] for c in commodities)),
            "commodities": rows}
"""


def umcf_plan(selected: str = "decomposition") -> dict:
    fits = {"constructive", "decomposition", selected}
    return strategy.parse_plan({
        "selected": selected, "families": list(dict.fromkeys([selected, "constructive"])),
        "considered": [{"family": f, "fits": f in fits, "why": f"{f}: {'fits the shared capacities' if f in fits else 'skipped here'}"}
                       for f in strategy.FAMILIES],
        "requirements": ["R1", "R2", "R3", "R4"], "construction": "reject every commodity, then route greedily",
        "decisions": ["the path or rejection of each commodity"],
        "moves": [{"name": "reroute one commodity", "cost": "one shortest path"}],
        "separable": ["R1"], "coupling": ["R2"] if selected in strategy.PRICED_FAMILIES else [],
        "recovery": "reroute or reject commodities until every capacity holds, then validate",
        "stopping": "the deadline or stagnation of the bound", "resources": "one Dijkstra per commodity and iteration",
        "experiment": {"hypothesis": "prices find better routings", "baseline": "the unchanged parent",
                       "measure": "development score", "abandon": "no gain on two seeds"}},
        method="reject-all", requirements=KINDS, allowed_families=strategy.FAMILIES)


def umcf_formulation(selected: str = "decomposition") -> Formulation:
    return Formulation(version=1, author="A1", problem_class="unsplittable multicommodity flow", sets="arcs A, commodities K",
                       parameters="capacity u, demand d, rejection cost r", variables="x[k,a], r[k] binary",
                       objective="min sum r_k d_k rejected", constraints="flow conservation (R1); capacity (R2)",
                       output_reconstruction="paths from x", requirements=list(UMCF_REQUIREMENTS), model_kind="exact",
                       methods=[Method(name="reject-all", family="constructive", plan="reject, then route", applies="yes",
                                       resources="fits", reproducible="yes", experiment="try", rank=1,
                                       strategy=umcf_plan(selected))])


def proposal_json(**changes) -> dict:
    data = {
        "sense": "minimize",
        "coupling": [{"requirement": "R2", "orientation": "<=", "expression": "sum_k d_k x[k,a] <= u_a for every arc a",
                      "multiplier": "nonnegative"}],
        "retained": ["R1"],
        "feasible_set": "per commodity: one path on arcs with capacity at least its demand, or rejection",
        "subproblems": [{"name": "commodity k", "decomposes_by": "commodity", "method": "Dijkstra on priced arcs",
                         "accuracy": "exact", "pool": "full"}],
        "recovery": {"algorithm": ["reroute", "reject", "restricted-master"],
                     "description": "route by priced pool paths on residual capacities, else reject; validate fully",
                     "keeps_best": True},
        "steps": {"initial": "zero prices on every arc", "rule": "lambda_a <- max(0, lambda_a + t g_a(x))",
                  "bounded": "t = min(4, 1/(1+k)) / max(1, ||g||)", "gap_based": False},
        "stop": ["time", "numeric", "stagnation", "zero-residual"],
        "claims": [{"kind": "lower-bound", "statement": "d(lambda) = -sum_a lambda_a u_a + sum_k min(r_k, d_k dist_k)",
                    "basis": "exact-subproblems"}],
        "argument": "weak duality: for lambda >= 0 and any feasible x, f(x) >= f(x) + lambda.g(x) >= d(lambda)",
    }
    data.update(changes)
    return data


def proposal_reply(data: dict, program: str | None = None) -> str:
    return as_json(data) + (f"\n```python\n{program}\n```\n" if program else "")


def parsed(**changes) -> dict:
    return R.parse_proposal(proposal_json(**changes), direction="minimize", requirements=KINDS, coupling=["R2"])


class ProposalSchemaTest(unittest.TestCase):
    def assertRejected(self, fragment: str, **changes):
        with self.assertRaises(ValueError) as caught:
            parsed(**changes)
        self.assertIn(fragment, str(caught.exception))

    def test_a_complete_proposal_is_normalized_versioned_and_digested(self):
        p = parsed()
        self.assertEqual((p["version"], p["schema"], p["proof"]), (1, R.PROPOSAL_VERSION, "claimed"))
        self.assertEqual(p["coupling"][0] | {}, {"requirement": "R2", "orientation": "<=", "multiplier": "nonnegative",
                                                 "normal_form": "g(x) = a.x - b <= 0",
                                                 "expression": "sum_k d_k x[k,a] <= u_a for every arc a"})
        self.assertEqual(p["normalized"]["sense"], "minimize")
        self.assertEqual(len(R.proposal_digest(p)), 64)
        self.assertEqual(R.proposal_digest(p), R.proposal_digest(json.loads(json.dumps(p))))
        maximize = R.parse_proposal(proposal_json(sense="maximize", claims=[
            {"kind": "upper-bound", "statement": "d bounds the revenue from above", "basis": "exact-subproblems"}]),
            direction="maximize", requirements=KINDS)
        self.assertTrue(maximize["normalized"]["negated"])
        equality = parsed(coupling=[{"requirement": "R2", "orientation": "==", "expression": "every arc is filled exactly",
                                     "multiplier": "free"}])
        self.assertEqual(equality["coupling"][0]["normal_form"], "h(x) = a.x - b = 0")

    def test_rules(self):
        self.assertRejected("the problem minimizes", sense="maximize")
        self.assertRejected("not one of the plan's coupling", coupling=[
            {"requirement": "R1", "orientation": "<=", "expression": "one path per commodity", "multiplier": "nonnegative"}])
        self.assertRejected("not a constraint requirement", coupling=[
            {"requirement": "R3", "orientation": "<=", "expression": "the objective as priced", "multiplier": "nonnegative"}])
        self.assertRejected("has a nonnegative multiplier, not free", coupling=[
            {"requirement": "R2", "orientation": "<=", "expression": "capacity of every arc", "multiplier": "free"}])
        self.assertRejected("has a free multiplier, not nonnegative", coupling=[
            {"requirement": "R2", "orientation": "==", "expression": "capacity of every arc", "multiplier": "nonnegative"}])
        self.assertRejected("keep every constraint that is not relaxed", retained=[])
        self.assertRejected("both relaxed", retained=["R1", "R2"])
        self.assertRejected('"accuracy"', subproblems=[{"name": "k", "method": "Dijkstra on priced arcs",
                                                         "accuracy": "roughly"}])
        self.assertRejected('"keeps_best" must be true', recovery={"algorithm": ["reject"], "keeps_best": False,
                                                                   "description": "reject everything that conflicts"})
        self.assertRejected("must include ['numeric']", stop=["time", "stagnation"])
        self.assertRejected("gives lower-bounds only", claims=[{"kind": "upper-bound", "basis": "exact-subproblems",
                                                                "statement": "the dual is an upper bound"}])
        self.assertRejected("needs a lower-bound claim", claims=[{"kind": "pruning", "basis": "exact-subproblems",
                                                                  "statement": "prune nodes above the bound"}])
        self.assertRejected("gap_based", claims=[], steps=dict(proposal_json()["steps"], gap_based=True))
        self.assertRejected('"justification"', claims=[{"kind": "lower-bound", "basis": "independent",
                                                        "statement": "an LP bound computed elsewhere"}])

    def test_a_claim_on_inexact_subproblems_is_guidance_only(self):
        for sub in ({"accuracy": "approximate", "pool": "full"}, {"accuracy": "exact", "pool": "restricted"},
                    {"accuracy": "heuristic", "pool": "full"}):
            with self.subTest(sub):
                p = parsed(subproblems=[{"name": "k", "decomposes_by": "commodity", "method": "a bounded search",
                                         **sub}])
                self.assertEqual((p["claims"][0]["status"], p["proof"]), ("guidance", "guidance"))
                self.assertIn("not a bound", p["claims"][0]["why"])
        independent = parsed(subproblems=[{"name": "k", "method": "a bounded search", "accuracy": "approximate"}],
                             claims=[{"kind": "lower-bound", "basis": "independent", "statement": "the LP bound",
                                      "justification": "an LP relaxation solved to optimality by a simplex method"}])
        self.assertEqual(independent["proof"], "claimed")  # a separate proof applies: still to be reviewed

    def test_removing_or_proving_claims_makes_a_new_version(self):
        p = parsed(claims=[*proposal_json()["claims"], {"kind": "pruning", "basis": "exact-subproblems",
                                                        "statement": "stop when the gap closes"}])
        gone = R.remove_claims(p, "rejected", "C4 found a gap")
        self.assertEqual((gone["version"], gone["proof"], gone["claims"]), (2, "rejected", []))
        self.assertEqual([c["id"] for c in gone["removed"]], ["K1", "K2"])  # the pruning claim goes with its bound
        self.assertNotEqual(R.proposal_digest(gone), R.proposal_digest(p))
        self.assertEqual(R.claims_allowed(gone), [])
        proved = R.mark_proved(p)
        self.assertEqual((proved["version"], proved["proof"]), (2, "proved"))
        self.assertEqual([c["id"] for c in R.claims_allowed(proved)], ["K1", "K2"])
        self.assertIn("REMOVED claim K1", R.render(gone))
        with self.assertRaises(ValueError):
            R.remove_claims(p, "proved", "no")


class A4ProposalTest(unittest.TestCase):
    def setUp(self):
        self.problem = problem.load(UMCF)
        self.f = umcf_formulation()
        self.parent = Candidate(solver=PARENT, origin="A2", method="reject-all", formulation_version=1)
        self.selection = strategy.select(self.parent, [self.f], strategy.settings({"relaxation": True}))

    def tearDown(self):
        llm.set_responder(None)

    def test_the_eligibility_split(self):
        self.assertEqual(self.selection["variant"], "decomposition")
        found = a4.paths(self.parent, self.selection)
        self.assertEqual((found["cuts"], found["decomposition"]), (False, True))  # a decomposable non-MIP parent
        self.assertIn("coupling R2", found["why"]["decomposition"])
        self.assertFalse(a4.paths(self.parent, None)["decomposition"])
        control = strategy.select(self.parent, [self.f], strategy.settings({"plan": True}))  # relaxation switch off
        self.assertFalse(a4.decomposition_applicable(self.parent, control))
        unsafe = Candidate(solver=PARENT.replace("_START = time.monotonic()", "_START = 0.0"), origin="A2",
                           method="reject-all")
        self.assertFalse(a4.decomposition_applicable(unsafe, strategy.select(unsafe, [self.f], strategy.settings(
            {"relaxation": True}))))
        mip = Candidate(solver=(FIXTURES.parent / "search_fixtures" / "knapsack_mip.py").read_text(), origin="A2",
                        uses_mip=True)
        self.assertEqual((a4.paths(mip)["cuts"], a4.paths(mip)["decomposition"]), (True, False))

    def test_a_proposal_is_recorded_with_its_version_digest_author_and_program(self):
        program = (HERE / "umcf_model.py").read_text()
        broken = proposal_json(coupling=[{"requirement": "R2", "orientation": "<=", "expression": "arc capacities",
                                          "multiplier": "free"}])
        fake = Script({"a4": [proposal_reply(broken), proposal_reply(proposal_json(), program)]})
        ctx = make_ctx(fake, overrides={"strategy": {"relaxation": True}})
        record = a4.propose_decomposition(self.problem, self.f, self.parent, ctx, strategy=self.selection,
                                          out_dir=ctx.run_dir / "research" / "decomposition")
        self.assertIsNotNone(record)
        self.assertEqual(ctx.budget.used["a4"], 2)  # charged to A4's share
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn("Coupling constraints: R2", prompt)
        self.assertIn("# Task: a decomposition proposal", prompt)
        self.assertIn("lower bounds for this problem", prompt)
        self.assertIn("has a nonnegative multiplier, not free", fake.requests[1][1][-1]["content"])
        self.assertEqual(fake.requests[0][0], "a4:decomposition")
        self.assertEqual((record["version"], record["proof"], record["parent"]), (1, "claimed", self.parent.id))
        self.assertEqual(record["sha256"], R.proposal_digest(record["proposal"]))
        self.assertEqual(record["author"]["models"], ctx.settings.models("a4")[:1])  # who actually answered
        self.assertEqual(record["plan_sha256"], self.selection["plan_sha256"])
        self.assertEqual(record["program"].strip(), program.strip())
        self.assertEqual(record["program_sha256"], hashlib.sha256(record["program"].encode()).hexdigest())
        saved = json.loads((ctx.run_dir / "research" / "decomposition" / "proposal-v1.json").read_text())
        self.assertEqual(saved["sha256"], record["sha256"])
        # an unsafe model program is sent back too
        fake = Script({"a4": [proposal_reply(proposal_json(), "import os\n" + program), proposal_reply(proposal_json())]})
        ctx = make_ctx(fake, overrides={"strategy": {"relaxation": True}})
        record = a4.propose_decomposition(self.problem, self.f, self.parent, ctx, strategy=self.selection,
                                          out_dir=ctx.run_dir / "d")
        self.assertIn("model program was rejected", fake.requests[1][1][-1]["content"])
        self.assertIsNone(record["program"])

    def test_no_call_when_the_decomposition_path_does_not_apply(self):
        fake = Script({})
        ctx = make_ctx(fake)
        control = strategy.select(self.parent, [umcf_formulation("constructive")], strategy.settings({"plan": True}))
        self.assertIsNone(a4.propose_decomposition(self.problem, self.f, self.parent, ctx, strategy=control,
                                                   out_dir=ctx.run_dir / "d"))
        self.assertEqual(fake.requests, [])


class BoundCheckTest(unittest.TestCase):
    """a4.check_bounds: the model program runs in the algorithm runtime (relaxation_probe.py); the framework enumerates
    the declared model and orders every value against A5's independently proven optima."""

    def setUp(self):
        self.ctx = make_ctx()
        self.program = (HERE / "umcf_model.py").read_text()
        self.cases = [Case(c.name, c.path, c.time_limit, kind="tiny") for c in problem.load(UMCF).public]
        self.optima = {"tiny_instance": 9.0, "small_instance": 16.0}

    def record(self, program):
        proposal = parsed()
        return {"proposal": proposal, "program": program, "sha256": R.proposal_digest(proposal)}

    def test_the_exact_claimed_bound_is_valid(self):
        found = a4.check_bounds(self.record(self.program), self.cases, self.optima, self.ctx)
        self.assertEqual(found["status"], "valid", found["why"])
        for row in found["cases"].values():
            self.assertTrue(row["claims"] and all(c["valid"] for c in row["claims"]))
            self.assertTrue(all(R.at_most(d["bound"], row["optimum"]) for d in row["duals"]))

    def test_a_restricted_pool_bound_is_refuted(self):
        pooled = self.program.replace("def claimed_bound(", "def exact_bound(").replace("def pool_bound(",
                                                                                       "def claimed_bound(")
        found = a4.check_bounds(self.record(pooled), self.cases, self.optima, self.ctx)
        self.assertEqual(found["status"], "refuted", found["why"])
        self.assertIn("not a bound", found["why"])

    def test_a_wrong_orientation_or_a_false_optimum_is_refuted(self):
        flipped = self.record(self.program)
        flipped["proposal"]["coupling"][0]["orientation"] = ">="
        self.assertEqual(a4.check_bounds(flipped, self.cases[:1], self.optima, self.ctx)["status"], "refuted")
        self.assertEqual(a4.check_bounds(self.record(self.program), self.cases[:1], {"tiny_instance": 7.0},
                                         self.ctx)["status"], "refuted")

    def test_the_program_must_check_the_claim_in_the_proposals_sense_and_cover_its_coupling(self):
        # Both objective directions give 0 at x=0, so comparing just the optimum cannot catch the wrong bound.
        program = """def relaxation_model(instance):
    model = {"sense": "maximize", "objective": {"x": 1}, "variables": {"x": [0, 1, "B"]},
             "constraints": [[{"x": 1}, None, 0]]}
    return {"model": model, "relaxed": [0], "requirements": {0: "R2"}}

def claimed_bound(instance, prices):
    return max(0, 1-prices[0])
"""

        def check(source):
            return a4.check_bounds(self.record(source), self.cases[:1], {"tiny_instance": 0}, self.ctx)

        self.assertEqual(check(program)["status"], "refuted")
        correct = program.replace("maximize", "minimize").replace("max(0, 1-prices[0])", "0")
        self.assertEqual(check(correct)["status"], "valid")
        for variant in (correct.replace("R2", "R9"), correct.replace('"relaxed": [0]', '"relaxed": []'),
                        correct.replace('{0: "R2"}', '{}'), correct.split("def claimed_bound")[0]):
            self.assertEqual(check(variant)["status"], "unchecked")
        self.assertEqual(check(correct.replace("return 0", "return float('-inf')"))["status"], "refuted")

    def test_without_a_program_an_optimum_or_a_working_model_nothing_is_checked(self):
        self.assertEqual(a4.check_bounds(self.record(None), self.cases, self.optima, self.ctx)["status"], "unchecked")
        self.assertEqual(a4.check_bounds(self.record(self.program), self.cases, {}, self.ctx)["status"], "unchecked")
        broken = "def relaxation_model(instance):\n    raise ValueError('no model')\n"
        found = a4.check_bounds(self.record(broken), self.cases[:1], self.optima, self.ctx)
        self.assertEqual(found["status"], "unchecked")
        self.assertIn("no model", found["why"])


class ReviewAndIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.problem = problem.load(UMCF)
        self.f = umcf_formulation()
        self.parent = Candidate(solver=PARENT, origin="A2", method="reject-all", formulation_version=1)
        sel = strategy.select(self.parent, [self.f], strategy.settings({"relaxation": True}))
        self.record = a4.proposal_record(parsed(), parent=self.parent, selection=sel,
                                         author={"role": "a4", "models": ["claude-opus-5-5"]}, program=None)
        self.kit = Kit(invariants=["I1: capacities hold"], verifier="", tiny=[], stress=[])

    def tearDown(self):
        llm.set_responder(None)

    def review(self, reply: dict, record=None):
        fake = Script({"a5": [as_json(reply)]})
        ctx = make_ctx(fake)
        out = a5.review_decomposition(self.problem, self.kit, self.f, record or self.record, {"status": "valid"}, ctx)
        return out, fake.requests[0][1][-1]["content"]

    def test_c4_reviews_the_mathematics(self):
        sound = {"guidance": "acceptable", "verdict": "sound", "assumptions": ["prices nonnegative"], "covered": True,
                 "gaps": [], "counterexample": None, "feedback": "fine"}
        review, prompt = self.review(sound)
        self.assertEqual((review.decision, review.evidence["claims"]), (PASS, "proved"))
        self.assertTrue(coordinator._proof_of(review, "reviews/C4-1.json")["accepted"])
        self.assertIn("# Task: checkpoint C4, a decomposition proposal", prompt)
        self.assertIn("multiplier nonnegative", prompt)
        partial, _ = self.review(sound | {"verdict": "incomplete", "gaps": ["the constant term is not shown"]})
        self.assertEqual((partial.decision, partial.evidence["claims"]), (PASS, "rejected"))  # guidance only
        self.assertFalse(coordinator._proof_of(partial, "r")["accepted"])
        defective, _ = self.review(sound | {"guidance": "defective", "gaps": ["R1 is relaxed nowhere but priced"]})
        self.assertEqual(defective.decision, REVISE)
        self.assertEqual(defective.findings[0].owner, "A4")

    def test_c3_shows_the_integrated_proposal_and_the_integration_rules(self):
        seen = []

        def critique(ctx, checkpoint, context, issues, **kw):
            seen.append(context)
            return None, "no model in this test"

        bound = {"sha256": "a" * 64, "version": 2, "proof": "rejected", "claims": [], "removed": [
            {"id": "K1", "status": "rejected"}], "review": "reviews/C4-1.json"}
        child = Candidate(solver=PARENT + "\n", origin="A2+A4", method="reject-all", parent=self.parent.id,
                          metrics={"decomposition": bound})
        with mock.patch.object(a5, "_critique_or_none", side_effect=critique):
            a5.review_candidate(self.problem, self.kit, self.parent, child, {}, make_ctx(), checkpoint="C3")
            a5.review_candidate(self.problem, self.kit, self.parent, self.parent, {}, make_ctx(), checkpoint="C3")
        self.assertIn("# Decomposition integrated by this candidate", seen[0])
        self.assertIn("no REMOVED claim appears", seen[0])
        self.assertIn('"K1"', seen[0])
        self.assertNotIn("Decomposition integrated", seen[1])  # any other candidate: unchanged

    def test_a2_integrates_the_approved_version_without_removed_claims(self):
        final = a4.revise_proposal(self.record, R.remove_claims(self.record["proposal"], "rejected", "C4 gap"),
                                   "claims rejected at C4")
        final["review"] = "reviews/C4-1.json"
        code = (HERE / "umcf_lagrangian.py").read_text()
        fake = Script({"a2": [a2_reply(code, {"R1": "_validate", "R2": "_validate", "R3": "_validate", "R4": "_render"})]})
        ctx = make_ctx(fake, overrides={"strategy": {"relaxation": True}})
        cand = a2.integrate_decomposition(self.problem, self.f, self.parent, final, ctx)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertEqual(fake.requests[0][0], "a2:decomposition")
        self.assertIn("## Approved decomposition proposal", prompt)
        self.assertIn("REMOVED claim K1", prompt)
        self.assertIn("never a hard constraint", prompt)
        self.assertEqual((cand.origin, cand.parent, cand.method), ("A2+A4", self.parent.id, "reject-all"))
        bound = cand.metrics["decomposition"]
        self.assertEqual((bound["sha256"], bound["version"], bound["proof"], bound["claims"]),
                         (final["sha256"], 2, "rejected", []))
        self.assertEqual(bound["removed"], [{"id": "K1", "status": "rejected"}])
        self.assertTrue(bound["boundaries"]["safe"])
        self.assertEqual((cand.metrics["strategy"]["variant"], cand.metrics["strategy"]["plan_sha256"]),
                         ("decomposition", final["plan_sha256"]))
        self.assertEqual(cand.metrics["first_run"]["status"], "ok")  # checker-accepted on the first public case


# ------------------------------------------------------------------------------------- the coordinator

RELAX_ON = {"strategy": {"relaxation": True}}


class CoordinatorDecompositionTest(unittest.TestCase):
    """The standalone coordinator (tests.test_coord_flow.Harness, non-MIP toy knapsack parents with safe boundaries)
    with A1's plan selecting decomposition: A4's proposal, the tiny-case checks, C4, A2's integration and variant R."""

    def harness(self, overrides=RELAX_ON, *, review=None, checks=None):
        from tests import test_coord_flow as flow
        from tests.test_strategy_plan import SAFE, harness_plan

        body = mock.patch.object(flow, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = flow.Harness(self, overrides=overrides)
        f = flow.formulation(1)
        f.methods[0].strategy = harness_plan("decomposition")
        h.mock_formulate.side_effect = lambda problem, ctx: f
        h.mock_evolve.side_effect = lambda *a, **kw: list(h.evolved)
        self.calls = {"propose": [], "review": [], "integrate": [], "checks": []}

        def propose(problem, formulation, baseline, ctx, *, strategy, out_dir, attempts=2):
            self.calls["propose"].append(strategy)
            data = proposal_json(sense="maximize", retained=[], coupling=[
                {"requirement": "R1", "orientation": "<=", "expression": "sum_i w_i x_i <= C", "multiplier": "nonnegative"}],
                claims=[{"kind": "upper-bound", "statement": "d(lambda) bounds the value", "basis": "exact-subproblems"}])
            p = R.parse_proposal(data, direction="maximize", requirements={"R1": "constraint"}, coupling=["R1"])
            return a4.proposal_record(p, parent=baseline, selection=strategy, program=None,
                                      author={"role": "a4", "models": ctx.settings.models("a4")[:1]})

        def judge(problem, kit, formulation, record, found, ctx):
            self.calls["review"].append((record, found))
            if review is not None:
                return review
            verdict = {"guidance": "acceptable", "verdict": "incomplete", "assumptions": ["x binary"], "covered": True,
                       "gaps": [], "feedback": "ok"}
            return Review("C4", PASS, f"decomposition {record['sha256'][:12]}", untested=["x binary"],
                          evidence={"verdict": verdict, "claims": "rejected"})

        def integrate(problem, formulation, parent, record, ctx, gate=()):
            self.calls["integrate"].append(record)
            p = record["proposal"]
            return Candidate(solver=flow.tagged("relax"), origin="A2+A4", method=parent.method, parent=parent.id,
                             metrics={"decomposition": {"sha256": record["sha256"], "version": record["version"],
                                                        "proof": p["proof"], "claims": [c["id"] for c in R.claims_allowed(p)],
                                                        "removed": [{"id": c["id"], "status": c["status"]}
                                                                    for c in p.get("removed") or []],
                                                        "review": record.get("review")}})

        def bound_checks(record, cases, optima, ctx):
            self.calls["checks"].append(optima)
            return checks or {"status": "unchecked", "why": "no model program"}

        for name, fn in (("propose_decomposition", (a4, propose)), ("review_decomposition", (a5, judge)),
                         ("integrate_decomposition", (a2, integrate)), ("check_bounds", (a4, bound_checks))):
            patcher = mock.patch.object(fn[0], name, side_effect=fn[1])
            patcher.start()
            self.addCleanup(patcher.stop)
        h.outcome = lambda tag, case: (OK, 12.0) if tag.startswith("relax") else (OK, 10.0)
        self.assertEqual(coordinator.baseline_phase(h.problem, h.ctx)["status"], "released")
        return h

    def comparison(self, h) -> dict:
        return {r["variant"]: r for r in json.loads((h.ctx.run_dir / "comparison.json").read_text())["rows"]}

    def test_a_decomposable_non_mip_parent_reaches_a4_and_its_variant_competes(self):
        h = self.harness()
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(len(self.calls["propose"]), 1)
        self.assertEqual(self.calls["propose"][0]["variant"], "decomposition")
        self.assertEqual(h.ctx.budget.calls["a3"], 100)  # A4 keeps its share: no reassignment to A3
        events = {(e["stage"], e["event"]) for e in state["history"]}
        self.assertIn(("A4", "decomposition only"), events)
        self.assertNotIn(("A4", "not applicable"), events)
        # the claim could not be checked on a tiny case: removed as guidance before C4; A2 got the guidance-only version
        self.assertEqual(self.calls["checks"], [{"tiny-a": 10.0}])
        reviewed, found = self.calls["review"][0]
        self.assertEqual((reviewed["version"], reviewed["proof"], found["status"]), (2, "guidance", "unchecked"))
        self.assertEqual(reviewed["proposal"]["removed"][0]["status"], "guidance")
        final = self.calls["integrate"][0]
        self.assertEqual((final["sha256"], final["proposal"]["claims"]), (reviewed["sha256"], []))
        rows = self.comparison(h)
        self.assertEqual(rows["R"]["origin"], "A2+A4")
        self.assertEqual(state["incumbent"]["origin"], "A2+A4")  # R won the comparison and passed C3
        record = json.loads((h.ctx.run_dir / "research" / "decomposition-1.json").read_text())
        self.assertTrue(record["admitted"])
        self.assertEqual([v["version"] for v in record["versions"]], [1, 2])
        self.assertEqual(record["final"], final["sha256"])
        bindings = [json.loads(b.read_text()) for b in sorted((h.ctx.run_dir / "reviews").glob("*.binding.json"))]
        c4 = next(b for b in bindings if b.get("artifact") == "decomposition proposal")
        self.assertEqual((c4["checkpoint"], c4["decision"], c4["artifact_sha256"], c4["author"]),
                         ("C4", PASS, reviewed["sha256"], "A4"))
        c3 = next(b for b in bindings if b.get("proposal_sha256"))
        self.assertEqual((c3["checkpoint"], c3["proposal_sha256"], c3["proposal_review"]),
                         ("C3", final["sha256"], c4["record"]))

    def test_proved_claims_need_a_sound_review_and_valid_checks(self):
        sound = Review("C4", PASS, "decomposition", untested=["x binary"], evidence={
            "verdict": {"verdict": "sound", "covered": True, "gaps": [], "assumptions": ["x binary"]}, "claims": "proved"})
        h = self.harness(review=sound, checks={"status": "valid", "why": "ordered"})
        coordinator.improve_phase(h.problem, h.ctx)
        final = self.calls["integrate"][0]
        self.assertEqual((final["proof"], final["version"]), ("proved", 2))
        self.assertEqual([c["status"] for c in final["proposal"]["claims"]], ["proved"])
        self.assertEqual(final["reviewed_sha256"], self.calls["review"][0][0]["sha256"])

    def test_a_claim_c4_does_not_accept_is_removed_before_the_variant_is_built(self):
        h = self.harness(checks={"status": "valid", "why": "ordered"})  # the review's verdict is "incomplete"
        coordinator.improve_phase(h.problem, h.ctx)
        reviewed = self.calls["review"][0][0]
        self.assertEqual(reviewed["proof"], "claimed")
        final = self.calls["integrate"][0]
        self.assertEqual((final["proof"], final["proposal"]["claims"]), ("rejected", []))
        self.assertEqual(final["proposal"]["removed"][0]["status"], "rejected")

    def test_a_proposal_c4_rejects_never_competes(self):
        h = self.harness(review=Review("C4", REVISE, "decomposition", findings=[Finding(observation="wrong sign",
                                                                                        owner="A4")]))
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(self.calls["integrate"], [])
        self.assertIn("not approved at C4", self.comparison(h)["R"]["skipped"])
        self.assertTrue(any(x.get("decomposition") for x in state["hypotheses"]))
        self.assertNotEqual(state["incumbent"]["origin"], "A2+A4")

    def test_every_switch_off_keeps_the_control(self):
        """DisabledModeTest for plan task 12: the same plan in the formulation, but no proposal, no R, no new record,
        and A3 gets A4's unused share exactly as before (neither A4 path applies)."""
        h = self.harness(overrides=None)
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(self.calls["propose"], [])
        self.assertNotIn("R", self.comparison(h))
        self.assertGreater(h.ctx.budget.calls["a3"], 100)  # the existing reassignment
        self.assertIn(("A4", "not applicable"), {(e["stage"], e["event"]) for e in state["history"]})
        self.assertFalse((h.ctx.run_dir / "research" / "decomposition-1.json").exists())
        self.assertNotIn("strategy", state)

    def test_an_ablation_attributes_a_failure_of_the_integrated_guidance_to_a4(self):
        h = self.harness()
        coordinator.improve_phase(h.problem, h.ctx)
        run = coordinator._Run(h.problem, h.ctx)
        cand = run.candidate(run.st["incumbent"])
        self.assertTrue(cand.metrics.get("decomposition"))
        h.outcome = lambda tag, case: (OK, 12.0) if not tag.startswith("relax") else ("infeasible", None)
        failing = [Case("reg-1", h.problem.public[0].path, 5, "regression", expected={"feasible": True})]
        owner, start = run.attribute(cand, failing)
        self.assertEqual((owner, start.id), ("A4", cand.parent))
        report = run.evaluate(cand, failing, "check")
        found = run.line_attribution(cand, report, failing)
        self.assertEqual((found["owner"], found["component"]), ("A4", "mathematical component (decomposition)"))


class PairedDecompositionCheckTest(unittest.TestCase):
    """fora.paired.decomposition_reasons: a nominee that integrates a decomposition must carry its line's admitted
    version, every claim proved, and an independent PASS at C4 bound to the reviewed version."""

    def setUp(self):
        import tempfile

        self.dir = Path(tempfile.mkdtemp(prefix="fora-relax-paired-"))
        self.addCleanup(__import__("shutil").rmtree, self.dir, ignore_errors=True)
        parent = Candidate(solver=PARENT, origin="A2", method="reject-all")
        sel = strategy.select(parent, [umcf_formulation()], strategy.settings(RELAX_ON["strategy"]))
        v1 = a4.proposal_record(parsed(), parent=parent, selection=sel, program=None,
                                author={"role": "a4", "models": ["claude-opus-5-5"]})
        v2 = a4.revise_proposal(v1, R.remove_claims(v1["proposal"], "guidance", "unchecked"), "removed")
        v2.update(review="reviews/C4-1.json", reviewed_sha256=v2["sha256"])
        self.v2 = v2
        (self.dir / "reviews").mkdir()
        (self.dir / "reviews" / "C4-1.json").write_text(json.dumps({"checkpoint": "C4", "decision": PASS}))
        self.binding = {"checkpoint": "C4", "decision": PASS, "artifact_sha256": v2["sha256"],
                        "reviewer_models_used": ["gpt-6.3-astra"], "author_models_used": ["claude-opus-5-5"]}
        self.write(versions=[v1, v2], final=v2["sha256"], binding=self.binding)
        self.cand = Candidate(solver=PARENT, origin="A2+A4", metrics={"decomposition": {"sha256": v2["sha256"]}})
        self.pin = {"experiment": {"pair": {"opus": "claude-opus-5-5", "astra": "gpt-6.3-astra"}}}

    def write(self, *, versions, final, binding, admitted=True):
        (self.dir / "research").mkdir(exist_ok=True)
        (self.dir / "research" / "decomposition-1.json").write_text(json.dumps(
            {"versions": versions, "admitted": admitted, "final": final}))
        (self.dir / "reviews" / "C4-1.binding.json").write_text(json.dumps(binding))

    def reasons(self):
        from fora import paired

        return paired.decomposition_reasons(self.dir, {"decomposition": "research/decomposition-1.json"}, self.cand,
                                            pin=self.pin, author_family="claude")

    def test_the_admitted_version_with_an_independent_c4_passes(self):
        self.assertEqual(self.reasons(), [])

    def test_rehashes_the_proposal_and_reads_the_c4_decision_as_well_as_the_binding(self):
        changed = json.loads(json.dumps(self.v2))
        changed["proposal"]["sense"] = "maximize"
        self.write(versions=[changed], final=changed["sha256"], binding=self.binding)
        self.assertIn("changed after review", self.reasons()[0])
        self.write(versions=[self.v2], final=self.v2["sha256"], binding=self.binding)
        (self.dir / "reviews" / "C4-1.json").write_text(json.dumps({"checkpoint": "C4", "decision": "HOLD"}))
        self.assertIn("PASS", self.reasons()[0])

    def test_a_changed_version_a_same_family_review_or_an_unproved_claim_holds(self):
        self.cand.metrics["decomposition"]["sha256"] = "0" * 64
        self.assertIn("not its line's admitted proposal version", self.reasons()[0])
        self.cand.metrics["decomposition"]["sha256"] = self.v2["sha256"]
        self.write(versions=[self.v2], final=self.v2["sha256"], binding=self.binding | {
            "reviewer_models_used": ["claude-opus-5-5"]})
        self.assertIn("self-review", " ".join(self.reasons()))
        self.write(versions=[self.v2], final=self.v2["sha256"], binding=self.binding | {"decision": "HOLD"})
        self.assertIn("PASS", " ".join(self.reasons()))
        claimed = json.loads(json.dumps(self.v2))
        claimed["proposal"]["claims"] = [{"id": "K1", "kind": "lower-bound", "status": "claimed", "statement": "d"}]
        self.write(versions=[claimed], final=claimed["sha256"], binding=self.binding)
        self.assertIn("not proved", " ".join(self.reasons()))


class PairedDecompositionRunTest(unittest.TestCase):
    """A paired run (tests.test_paired.Paired) with [strategy] relaxation and A1's plan selecting decomposition: both
    tracks and both starting points (the pinned incumbent copy and the fresh build, non-MIP parents) reach A4's
    decomposition path; R is nominated with its proposal bound, and finalize admits it only with an independent C4."""

    def run_paired(self):
        from tests import test_coord_flow as flow
        from tests import test_paired as tp
        from tests.test_strategy_plan import SAFE, harness_plan
        from fora.agents import a1_formulation as a1

        body = mock.patch.object(tp, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = tp.Paired(self, sets=["strategy.relaxation=true"])
        h.seed_incumbent("inc")
        h.values["relax"] = 12.0
        plan = harness_plan("decomposition")
        seen = {"propose": [], "integrate": []}

        def formulate(problem, ctx):
            ctx.ask("a1", [{"role": "user", "content": "formulate"}])
            f = flow.formulation(1)
            f.methods[0].strategy = dict(plan)
            return f

        def propose(problem, formulation, baseline, ctx, *, strategy, out_dir, attempts=2):
            ctx.ask("a4:decomposition", [{"role": "user", "content": "propose"}])
            seen["propose"].append((ctx.run_dir.name, tp.tag_of(baseline.solver), strategy["variant"]))
            data = proposal_json(sense="maximize", retained=[], claims=[], coupling=[
                {"requirement": "R1", "orientation": "<=", "expression": "sum_i w_i x_i <= C", "multiplier": "nonnegative"}])
            proposal = R.parse_proposal(data, direction="maximize", requirements={"R1": "constraint"}, coupling=["R1"])
            return a4.proposal_record(proposal, parent=baseline, selection=strategy, program=None,
                                      author={"role": "a4", "models": tracks_models(ctx)})

        def judge(problem, kit, formulation, record, found, ctx):
            ctx.ask("a5:decomposition", [{"role": "user", "content": "review"}])
            return Review("C4", PASS, f"decomposition {record['sha256'][:12]}", untested=["x binary"],
                          evidence={"verdict": {"guidance": "acceptable", "verdict": "none", "covered": True, "gaps": [],
                                                "assumptions": ["x binary"]}, "claims": "none"})

        def integrate(problem, formulation, parent, record, ctx, gate=()):
            ctx.ask("a2:decomposition", [{"role": "user", "content": "integrate"}])
            seen["integrate"].append(record["sha256"])
            return Candidate(solver=tp.tagged(f"relax-{tp.tag_of(parent.solver)}-{ctx.run_dir.name}"), origin="A2+A4",
                             method=parent.method, parent=parent.id,
                             metrics={"decomposition": {"sha256": record["sha256"], "version": record["version"],
                                                        "proof": record["proof"], "claims": [], "removed": [],
                                                        "review": record.get("review")}})

        def tracks_models(ctx):
            from fora import tracks

            return tracks.models_used(ctx.run_dir, ["a4"])

        with mock.patch.object(a1, "formulate", side_effect=formulate), \
                mock.patch.object(a4, "propose_decomposition", side_effect=propose), \
                mock.patch.object(a5, "review_decomposition", side_effect=judge), \
                mock.patch.object(a2, "integrate_decomposition", side_effect=integrate):
            record = h.run()
        return h, record, seen

    def test_both_lines_of_both_tracks_reach_the_decomposition_path_and_r_is_nominated(self):
        from tests import test_paired as tp

        h, record, seen = self.run_paired()
        self.assertEqual({(run, variant) for run, _tag, variant in seen["propose"]},
                         {(t, "decomposition") for t in tp.NAMES})
        lines = set()
        for track in tp.NAMES:
            state = h.state(track)
            for tag, line in state["paired"]["lines"].items():
                if not line.get("decomposition"):
                    continue
                lines.add((track, tag))
                variants = {v["variant"]: v for v in line.get("variants") or []}
                self.assertTrue(variants["R"].get("candidate"), variants)
                self.assertEqual(line["budget"]["search"]["calls"]["a4"], 1)  # the proposal, within A4's share
            nominees = [n for n in state["paired"].get("nominees") or [] if n.get("variant") == "R"]
            self.assertTrue(nominees, state["paired"].get("lines"))
            for nominee in nominees:
                self.assertTrue(nominee["decomposition"].startswith("research/"))
                binding = json.loads((h.run_dir / track / nominee["review_record"]).with_suffix(".binding.json")
                                     .read_text())
                self.assertEqual((binding["checkpoint"], binding["decision"]), ("C3", PASS))
                self.assertTrue(binding["proposal_sha256"])
                self.assertTrue(binding["independent"], binding)
        self.assertEqual(lines, {(t, line) for t in tp.NAMES for line in ("incumbent", "fresh")})
        held = [e for e in record.get("held") or [] if e.get("variant") == "R"]
        self.assertEqual(held, [], held)  # the C4 reviews were independent: finalize admits every R nominee
        self.assertEqual(len([c for c in record["contenders"] if c != "control"]), 4, record["contenders"])


# The existing path search of the first experiment (a live submission beside this checkout; read-only, skipped when absent)
EXISTING = ROOT.parent / "AgenticOR-five" / "submissions" / "20261222-paired" / "algorithms" / "barnhart2000" / "solve.py"


class ComparisonHarnessTest(unittest.TestCase):
    """tests/relaxation_compare.py (the first experiment's harness): the reference Lagrangian solver, and the existing
    path search when it is present (read-only), under the framework's native runner on the fixture instances."""

    def setUp(self):
        import tempfile

        self.out = Path(tempfile.mkdtemp(prefix="fora-relax-compare-"))
        self.addCleanup(__import__("shutil").rmtree, self.out, ignore_errors=True)

    def test_the_reference_solver_reaches_the_enumerated_optima_with_valid_bounds(self):
        from tests import relaxation_compare

        result = relaxation_compare.compare(self.out / "a", python=algo_python(), limit=10)
        self.assertEqual(sorted(p.name for p in (self.out / "a").iterdir()), ["comparison.json"])
        rows = {r["instance"]: r for r in result["rows"]}
        self.assertEqual({k: r["optimum"]["value"] for k, r in rows.items()},
                         {"tiny_instance": 9.0, "small_instance": 16.0})
        for row in rows.values():
            self.assertEqual(row["label"], "fixture")
            self.assertTrue(row["lagrangian"]["ok"])
            self.assertEqual(row["lagrangian"]["objective"], row["optimum"]["value"])
            self.assertTrue(row["bound_valid"])
            self.assertGreaterEqual(row["lagrangian_gap"], -R.slack(row["optimum"]["value"]))

    @unittest.skipUnless(EXISTING.is_file(), "the existing path-search solver (live submission) is absent")
    def test_the_existing_path_search_runs_read_only_on_the_same_instances(self):
        from tests import relaxation_compare

        before = hashlib.sha256(EXISTING.read_bytes()).hexdigest()
        result = relaxation_compare.compare(self.out / "b", python=algo_python(), existing=EXISTING, limit=10)
        self.assertEqual(hashlib.sha256(EXISTING.read_bytes()).hexdigest(), before)
        self.assertEqual(result["solvers"]["existing"]["sha256"], before)
        for row in result["rows"]:
            self.assertTrue(row["existing"]["ok"], row)
            self.assertTrue(R.at_most(row["optimum"]["value"], row["existing"]["objective"]))
        self.assertEqual(sorted(p.name for p in (self.out / "b").iterdir()), ["comparison.json"])


class WorkPlanTest(unittest.TestCase):
    def test_the_launch_plan_reserves_the_decomposition_variant_only_when_it_may_run(self):
        from fora import track_lines

        common = dict(lines=["incumbent", "fresh"], dev=[10, 10], sealed=[10], checks=[10], workers=1, seen=None,
                      finalists=1, cuts={"incumbent": False, "fresh": True}, prepare_s=60.0, build_s=60.0, probe_s=60.0)
        control = track_lines.work_plan({}, **common)
        relax = track_lines.work_plan({}, **common, decomposition={"incumbent": True, "fresh": True})
        self.assertEqual(track_lines.work_plan({}, **common, decomposition=None), control)  # the control, unchanged
        for tag in ("incumbent", "fresh"):
            self.assertEqual(relax["lines"][tag]["variants"], control["lines"][tag]["variants"] + 1)


class Python312Test(unittest.TestCase):
    def test_relaxation_imports_under_the_evolve_interpreter(self):
        import subprocess

        from tests.support import ROOT

        python = ROOT / ".venv-evolve" / "bin" / "python"
        if not python.exists():
            self.skipTest("no .venv-evolve")
        script = ("from fora import types, engine, llm, safety, evolve_worker, strategy, relaxation\n"
                  "n = relaxation.normalize({'objective': {'x': 1}, 'variables': {'x': [0, 1, 'B']}, "
                  "'constraints': [[{'x': 1}, 1, None]]}, [0])\nprint(relaxation.dual(n, {0: 2.0}).value)\n")
        done = subprocess.run([str(python), "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), "1.0", done.stderr)


if __name__ == "__main__":
    unittest.main()
