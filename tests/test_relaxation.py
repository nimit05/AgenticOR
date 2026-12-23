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

import importlib.util
import itertools
import json
import math
import runpy
import time
import unittest
from pathlib import Path

from fora import engine, problem, relaxation as R, safety
from tests.support import FIXTURES, algo_python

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
