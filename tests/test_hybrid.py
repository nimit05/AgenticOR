"""Plan task 13: combine methods only after testing each one (fora.hybrid, fora.alns pricing section, fora.ablation's
five-variant ablation). Offline: fake model replies, fake clocks, and hand-written TEST ASSETS on the toy unsplittable
multicommodity flow fixture: tests/fixtures/hybrid/umcf_hybrid.py (a price-guided ALNS), umcf_greedy.py (the parent's
construction), tests/fixtures/relaxation/umcf_lagrangian.py (relaxation with recovery) and the contested instance
tests/fixtures/hybrid/instances/contested_instance.json (enumerated optimum 45; the greedy parent gets 94).

    starter/.venv/bin/python -B -m unittest tests.test_hybrid -v

Every ablation number asserted here is a FIXTURE result (two tiny instances), not evidence about any benchmark.
"""

import copy
import importlib.util
import itertools
import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import ablation, alns, engine, evolve_eval, hybrid, llm, problem, relaxation as R, safety, strategy
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.types import (ADV_VALIDATION, CHECKER_ERROR, OK, STRESS, TIMEOUT, TINY, TRAIN, VALIDATION, BudgetExceeded,
                        Candidate, Case, Kit, Report, RunResult)
from tests.support import FIXTURES, ROOT, Script, algo_python, make_ctx
from tests.test_a1a2_samples import GREEDY, a2_reply
from tests.test_alns import KNAPSACK_ALNS  # an ALNS-layout body for the paired harness (toy knapsack)
from tests.test_relaxation import parsed, umcf_formulation

HERE = FIXTURES / "hybrid"
UMCF = FIXTURES / "problems" / "toyumcf"
BODY = (HERE / "umcf_hybrid.py").read_text()
GREEDY_UMCF = (HERE / "umcf_greedy.py").read_text()
LAGRANGIAN = (FIXTURES / "relaxation" / "umcf_lagrangian.py").read_text()
CONTESTED = HERE / "instances" / "contested_instance.json"
PRICING_LINES = ('    "pricing": {"enabled": True, "priced": ["contested_removal"], "share": 0.5,\n'
                 '                "refresh": {"every": 40, "min_left": 0.25}, "iterations": 30, "step": 2.0},\n')
UNPRICED = BODY.replace(PRICING_LINES, "")  # the same search without a pricing section (an ALNS body)
ON = {"strategy": {"plan": True, "alns": True, "relaxation": True, "hybrid": True}}
MAPPING = {"R1": "_validate", "R2": "_validate", "R3": "_objective", "R4": "_render"}


def umcf():
    return problem.load(UMCF)


def contested(kind: str = TINY, limit: int = 10) -> Case:
    """The contested instance with its independently enumerated optimum (enumerate() below)."""
    return Case("contested", str(CONTESTED), limit, kind, expected={"feasible": True, "objective": 45.0})


def enumerate_optimum(path: Path) -> float:
    """The optimum by direct enumeration of every commodity's simple paths and rejection (independent of the solvers)."""
    data = json.loads(Path(path).read_text())
    arcs, comms = data["network"]["arcs"], data["commodities"]["commodity_list"]
    out = {}
    for a in arcs:
        out.setdefault(a["from_node"], []).append(a)

    def paths(node, goal, used):
        if node == goal:
            yield []
            return
        for a in out.get(node, []):
            if a["arc_id"] not in used:
                for rest in paths(a["to_node"], goal, used | {a["arc_id"]}):
                    yield [a["arc_id"]] + rest

    options = [[None] + list(paths(c["origin"], c["destination"], frozenset())) for c in comms]
    best = None
    for combo in itertools.product(*options):
        load, cost = {}, 0.0
        for c, path in zip(comms, combo):
            if path is None:
                cost += c["artificial_arc_cost"] * c["demand"]
                continue
            for j in path:
                load[j] = load.get(j, 0) + c["demand"]
                cost += arcs[j]["cost"] * c["demand"]
        if all(load[j] <= arcs[j]["capacity"] for j in load):
            best = cost if best is None else min(best, cost)
    return best


_LOADED = [0]


def load_body(code: str = BODY):
    """The fixture body as a module, in this process (for a fake clock)."""
    _LOADED[0] += 1
    spec = importlib.util.spec_from_loader(f"umcf_hybrid_{_LOADED[0]}", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(code, str(HERE / "umcf_hybrid.py"), "exec"), module.__dict__)  # noqa: S102 - a test asset
    return module


class FakeClock:
    """time.monotonic for the fixture in this process: advances a fixed step at every reading."""

    def __init__(self, step: float = 1e-5):
        self.now, self.step = 0.0, step

    def monotonic(self) -> float:
        self.now += self.step
        return self.now


def solve_with_clock(module, data: dict, *, limit: int = 2, seed: int = 0, step: float = 1e-5) -> dict:
    module.time = FakeClock(step)
    module._START = 0.0
    return module.solve(copy.deepcopy(data), limit, seed=seed)


def checked(path: Path, solution: dict) -> str:
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "solution.json"
        out.write_text(json.dumps(solution))
        return engine.check(algo_python(), umcf().checker, str(path), out)[0]


def run(source: str, cases: list[Case]) -> Report:
    p = umcf()
    return engine.evaluate(source, cases, slug=p.slug, python=algo_python(), checker=p.checker, workers=2)


# ------------------------------------------------------------------------------------------------- layout


class LayoutTest(unittest.TestCase):
    def test_the_reference_hybrid_follows_the_alns_contract_with_its_pricing_section(self):
        for code in (BODY, GREEDY_UMCF):
            safety.check(code)
            self.assertTrue(safety.imports(code) <= {"time", "math", "random", "heapq"})  # no fora, no ALNS package
        self.assertTrue(strategy.boundaries(BODY)["safe"])
        found = alns.layout(BODY, priced=True)
        self.assertTrue(found["ok"], found["problems"])
        self.assertTrue(found["control"])  # equal initial weights
        self.assertEqual(found["pricing"], {"enabled": True, "priced": ["contested_removal"], "share": 0.5,
                                            "refresh": {"every": 40, "min_left": 0.25}})
        self.assertEqual(alns.gaps(BODY, priced=True), [])
        self.assertEqual(alns.unpriced(BODY)["pricing"]["enabled"], False)
        self.assertEqual(alns.unpriced(UNPRICED), {})
        self.assertIn("hybrid", alns.VARIANTS)
        self.assertEqual(enumerate_optimum(CONTESTED), 45.0)

    def test_an_alns_body_is_not_a_hybrid_and_pricing_defects_are_named(self):
        self.assertTrue(alns.layout(UNPRICED)["ok"])  # a valid ALNS body: pricing is optional there ...
        self.assertIsNone(alns.layout(UNPRICED)["pricing"])
        self.assertTrue(any('no "pricing" section' in g for g in alns.gaps(UNPRICED, priced=True)))  # ... not here
        cases = {
            "(0, 1)": BODY.replace('"share": 0.5', '"share": 1.0'),
            "names every operator": BODY.replace('"priced": ["contested_removal"]', '"priced": ["random_removal", '
                                                 '"costly_removal", "contested_removal", "greedy_repair", '
                                                 '"regret_repair"]'),
            "without a weight": BODY.replace('"priced": ["contested_removal"]', '"priced": ["price_everything"]'),
            '"refresh"': BODY.replace('"refresh": {"every": 40, "min_left": 0.25}', '"refresh": {"every": 40}'),
            '["min_left"]': BODY.replace('"min_left": 0.25', '"min_left": 1.5'),
            "misses the key(s) ['share']": BODY.replace(' "share": 0.5,', ""),
            '"enabled"] must be true in the hybrid': BODY.replace('"pricing": {"enabled": True',
                                                                  '"pricing": {"enabled": False'),
        }
        for fragment, code in cases.items():
            with self.subTest(fragment):
                found = alns.layout(code, priced=True)
                self.assertFalse(found["ok"])
                self.assertTrue(any(fragment in p for p in found["problems"]), found["problems"])
        self.assertTrue(alns.layout(cases['"enabled"] must be true in the hybrid'])["ok"])  # an ALNS body may carry it off


# ----------------------------------------------------------------------------------------------- A2, A3, A4, A5


def hybrid_parent(code: str = UNPRICED) -> Candidate:
    return Candidate(solver=code, origin="A2", method="reject-all", formulation_version=1)


class A2HybridTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_a_hybrid_method_is_built_as_the_unpriced_alns_first(self):
        f = umcf_formulation("hybrid")
        fake = Script({"a2": [a2_reply(UNPRICED, MAPPING)]})
        ctx = make_ctx(fake, overrides=ON)
        cand = a2.build(umcf(), f, f.methods[0], ctx)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn(alns.A2_CONTRACT, prompt)
        self.assertIn(hybrid.A2_BUILD, prompt)
        self.assertLess(prompt.index("ALNS CONTRACT"), prompt.index("HYBRID (this method"))
        self.assertEqual([r[0] for r in fake.requests], ["a2:build"])  # an unpriced ALNS has no layout gap here
        self.assertEqual(cand.metrics["strategy"]["variant"], "hybrid")
        for values in ({"plan": True, "alns": True, "relaxation": True}, {"plan": True, "alns": True}):
            self.assertEqual(hybrid.a2_section(f.methods[0], strategy.DEFAULTS | values), "")  # hybrid switch off

    def test_the_approved_prices_are_integrated_into_the_tested_alns_with_the_pricing_layout(self):
        f = umcf_formulation("hybrid")
        base = hybrid_parent(UNPRICED.replace('"max_moves": 240', '"max_moves": 200'))
        sel = strategy.select(base, [f], strategy.settings(ON["strategy"]))
        self.assertEqual(sel["variant"], "hybrid")
        record = a4.proposal_record(parsed(claims=[]), parent=base, selection=sel, program=None,
                                    author={"role": "a4", "models": ["claude-opus-5-5"]})
        record["review"] = "reviews/C4-1.json"
        fake = Script({"a2": [a2_reply(UNPRICED, MAPPING), a2_reply(BODY, MAPPING)]})
        ctx = make_ctx(fake, overrides=ON)
        cand = hybrid_integrated = a2.integrate_hybrid(umcf(), f, base, record, ctx)
        self.assertEqual([r[0] for r in fake.requests], ["a2:hybrid", "a2:fix"])  # charged to A2's share
        prompt = fake.requests[0][1][-1]["content"]
        for part in ("the tested unpriced ALNS", "## Approved decomposition proposal", hybrid.INTEGRATION, hybrid.TASK,
                     "never a hard constraint", "ALNS CONTRACT"):
            self.assertIn(part, prompt)
        self.assertIn('no "pricing" section', fake.requests[1][1][-1]["content"])  # the priced layout is contract
        self.assertEqual(cand.solver.strip(), BODY.strip())
        self.assertEqual((cand.origin, cand.parent, cand.method), ("A2+A4", base.id, "reject-all"))
        self.assertEqual(cand.metrics["decomposition"]["sha256"], record["sha256"])  # bound like variant R
        self.assertEqual(cand.metrics["strategy"]["variant"], "hybrid")
        found = cand.metrics["hybrid"]
        self.assertEqual((found["alns_body"], found["proposal_sha256"], found["layout_ok"]), (base.id, record["sha256"],
                                                                                              True))
        self.assertEqual(found["unpriced"]["pricing"]["enabled"], False)
        self.assertEqual(hybrid_integrated.metrics["first_run"]["status"], OK)

    def test_a3_a4_and_a5_get_the_hybrid_texts_only_for_a_hybrid(self):
        f = umcf_formulation("hybrid")
        base = hybrid_parent(BODY)
        sel = strategy.select(base, [f], strategy.settings(ON["strategy"]))
        ctx = make_ctx(overrides=ON)
        cases = [Case(c.name, c.path, 2, TRAIN) for c in umcf().public]
        job = a3.build_job(umcf(), base, f, cases, {}, ctx, out_dir=ctx.run_dir / "evo", iterations=2, top=1,
                           max_calls=2, strategy=sel)
        for phase in job["phases"]:
            self.assertIn("# Adaptive large neighbourhood search (variant alns)", phase["system"])
            self.assertIn("# Hybrid (price-guided ALNS)", phase["system"])
        section = job["strategy"]["alns"]
        self.assertEqual((section["variant"], section["layout"]["pricing"]["priced"]), ("hybrid", ["contested_removal"]))
        unpriced_job = a3.build_job(umcf(), hybrid_parent(), f, cases, {}, ctx, out_dir=ctx.run_dir / "evo2",
                                    iterations=2, top=1, max_calls=2, strategy=strategy.select(hybrid_parent(), [f],
                                                                                                ctx.settings))
        self.assertTrue(alns.wanted(unpriced_job))  # an unpriced hybrid parent: the ALNS rules only
        self.assertFalse(any("# Hybrid (price-guided" in p["system"] for p in unpriced_job["phases"]))
        # A4: the same decomposition path, with the hybrid's note
        self.assertTrue(a4.decomposition_applicable(base, sel))
        self.assertIn("A1's plan selects hybrid", a4.paths(base, sel)["why"]["decomposition"])
        self.assertIn(hybrid.A4_NOTE, a4._proposal_prompt(umcf(), f, base, sel))
        relax = strategy.select(base, [umcf_formulation()], strategy.settings({"relaxation": True}))
        self.assertNotIn(hybrid.A4_NOTE, a4._proposal_prompt(umcf(), f, base, relax))
        # A5 at C3: the hybrid check beside the decomposition's
        seen = []

        def critique(ctx, checkpoint, context, issues, **kw):
            seen.append(context)
            return None, "no model in this test"

        child = Candidate(solver=BODY + "\n", origin="A2+A4", method="reject-all", parent=base.id,
                          metrics={"hybrid": hybrid.record(base, {"sha256": "a" * 64, "version": 1}, BODY)})
        kit = Kit(invariants=["I1: capacities hold"], verifier="", tiny=[], stress=[])
        with mock.patch.object(a5, "_critique_or_none", side_effect=critique):
            a5.review_candidate(umcf(), kit, base, child, {}, make_ctx(), checkpoint="C3")
            a5.review_candidate(umcf(), kit, base, base, {}, make_ctx(), checkpoint="C3")
        self.assertIn("# Hybrid integrated by this candidate", seen[0])
        self.assertIn("capped by ALNS_CONFIG", seen[0])
        self.assertNotIn("Hybrid integrated", seen[1])

    def test_the_evaluator_holds_a_hybrids_children_to_its_pricing_section(self):
        p = umcf()
        job = {"mode": "solver", "slug": p.slug, "direction": p.direction, "python": algo_python(),
               "checker": p.checker, "cases": [Case(c.name, c.path, 2, TRAIN).to_dict() for c in p.public],
               "references": {}, "workers": 2, "seed_program": BODY, "fixed_strengthening": None,
               "out": tempfile.mkdtemp(prefix="fora-hybrid-eval-"), "screen": {"enabled": False},
               "strategy": {"variant": "hybrid", "alns": alns.job_section({"variant": "hybrid"}, BODY, [])}}
        for child, fragment in ((UNPRICED, "is gone"), (BODY.replace('"share": 0.5', '"share": 1.0'), "(0, 1)")):
            with self.subTest(fragment), mock.patch.object(engine, "evaluate") as never:
                metrics, artifacts, _extra = evolve_eval.evaluate_solver(job, child)
                never.assert_not_called()
                self.assertEqual(metrics["combined_score"], 0.0)
                self.assertIn(fragment, artifacts["alns_layout"])
        metrics, artifacts, extra = evolve_eval.evaluate_solver(job, BODY)
        self.assertEqual(metrics["feasible"], 1.0)
        self.assertIn("pricing on", artifacts["alns"])
        self.assertGreater(extra["alns"]["summary"]["pricing"]["priced_moves"]["attempted"], 0)


# ------------------------------------------------------------------------------- the reference hybrid's contract


class FixtureContractTest(unittest.TestCase):
    """The hybrid rules on the reference solver: in this process (fake clock) and through the engine with the
    fixture's published-style checker."""

    def test_priced_and_unpriced_operators_are_mixed_and_the_priced_share_is_capped(self):
        module = load_body()
        rng = __import__("random").Random(3)
        names = ["random_removal", "costly_removal", "contested_removal"]
        weights = {"random_removal": 0.01, "costly_removal": 0.01, "contested_removal": 100.0}  # a misleading price
        config = dict(module.ALNS_CONFIG)
        picks = [module.choose(names, weights, config, rng, ["contested_removal"], 0.5) for _ in range(4000)]
        share = picks.count("contested_removal") / len(picks)
        self.assertLess(share, 0.55)  # capped at the share, although its weight is 10,000 times the others'
        self.assertGreater(share, 0.45)
        uncapped = [module.choose(names, weights, config, rng) for _ in range(2000)]
        self.assertGreater(uncapped.count("contested_removal") / len(uncapped), 0.9)
        answer = solve_with_clock(module, json.loads(CONTESTED.read_text()), seed=1)
        stats = module.ALNS_STATS
        self.assertEqual(answer["objective_value"], 45.0)
        self.assertEqual(checked(CONTESTED, answer), OK)
        self.assertGreater(stats["operators"]["contested_removal"]["attempted"], 0)
        self.assertGreater(stats["operators"]["random_removal"]["attempted"] + stats["operators"]["costly_removal"]
                           ["attempted"], 0)
        self.assertEqual(set(stats["pricing"]["contested"][:2]), {1, 7})  # the arcs every greedy route wants
        self.assertGreater(stats["pricing"]["refreshes"], 1)

    def test_prices_are_refreshed_only_when_enough_time_remains(self):
        data = json.loads(CONTESTED.read_text())
        quick = load_body(BODY.replace('"max_moves": 240', '"max_moves": 0'))  # until the deadline
        solve_with_clock(quick, data, limit=2, step=2e-5)
        pricing = quick.ALNS_STATS["pricing"]
        self.assertGreater(pricing["refreshes"], 0)
        self.assertGreater(pricing["skipped"], 0)  # near the deadline the refresh is skipped, never started
        moves = quick.ALNS_STATS["moves"]
        self.assertGreater(moves // 40, pricing["refreshes"] - 1)
        strict = load_body(BODY.replace('"min_left": 0.25', '"min_left": 0.99'))
        solve_with_clock(strict, data, seed=2, step=1e-4)
        self.assertEqual(strict.ALNS_STATS["pricing"]["refreshes"], 1)  # the first pricing only
        self.assertEqual(strict.ALNS_STATS["pricing"]["skipped"], strict.ALNS_STATS["moves"] // 40)
        self.assertGreater(strict.ALNS_STATS["pricing"]["skipped"], 0)

    def test_a_pricing_failure_falls_back_to_the_unpriced_search_and_keeps_the_best_answer(self):
        broken = BODY.rstrip() + ("\n\n\ndef _price_loop(data, prices, iterations, step0, deadline):\n"
                                  "    raise ArithmeticError('a non-finite price')\n")
        module = load_body(broken)
        answer = solve_with_clock(module, json.loads(CONTESTED.read_text()), seed=1)
        stats = module.ALNS_STATS
        self.assertEqual((stats["pricing"]["failures"], stats["pricing"]["fallback"]), (1, True))
        self.assertEqual(stats["operators"]["contested_removal"]["attempted"], 0)  # pricing switched off ...
        self.assertEqual(answer["objective_value"], 45.0)  # ... and the unpriced search still found the optimum
        self.assertEqual(checked(CONTESTED, answer), OK)
        late = BODY.rstrip() + ("\n\n\n_PRICE = _price_loop\n_CALLS = [0]\n\n\n"
                                "def _price_loop(data, prices, iterations, step0, deadline):\n"
                                "    _CALLS[0] += 1\n    if _CALLS[0] > 1:\n        return [float('nan')] * len(prices)"
                                "\n    return _PRICE(data, prices, iterations, step0, deadline)\n")
        report = run(alns.develop(engine.compose(late)), [contested()])
        row = report.results[0]
        self.assertEqual((row.status, row.objective), (OK, 45.0))
        stats = alns.diagnostics_of(row)  # a NaN price vector after the first answer: rejected, pricing off
        self.assertEqual((stats["pricing"]["refreshes"], stats["pricing"]["failures"], stats["pricing"]["fallback"]),
                         (1, 1, True))
        guarded = BODY.rstrip() + ("\n\n\n_PRICE = _price_loop\n_CALLS = [0]\n\n\n"
                                   "def _price_loop(data, prices, iterations, step0, deadline):\n"
                                   "    _CALLS[0] += 1\n    if _CALLS[0] > 1:\n"
                                   "        raise ArithmeticError('a non-finite price')\n"
                                   "    return _PRICE(data, prices, iterations, step0, deadline)\n")
        row = run(alns.develop(engine.compose(guarded)), [contested()]).results[0]
        stats = alns.diagnostics_of(row)
        self.assertEqual((row.status, row.objective), (OK, 45.0))  # an exception after the first answer likewise
        self.assertEqual((stats["pricing"]["refreshes"], stats["pricing"]["failures"], stats["pricing"]["fallback"]),
                         (1, 1, True))

    def test_the_answer_bytes_never_depend_on_the_diagnostics_and_the_seed_replays(self):
        source = engine.compose(BODY)
        released, developed = run(source, [contested()]), run(alns.develop(source), [contested()])
        self.assertEqual(released.results[0].output_sha256, developed.results[0].output_sha256)
        self.assertNotIn(alns.MARK, released.results[0].log)
        data = json.loads(CONTESTED.read_text())
        first, second = load_body(), load_body()
        self.assertEqual(solve_with_clock(first, data, seed=5), solve_with_clock(second, data, seed=5))
        self.assertEqual(first.ALNS_STATS["operators"], second.ALNS_STATS["operators"])


# ----------------------------------------------------------------------------------------------- diagnostics


class DiagnosticsTest(unittest.TestCase):
    def test_priced_operator_use_is_reported_apart(self):
        stats = {"operators": {"contested_removal": {"attempted": 4, "accepted": 2, "repaired": 4, "improving": 1,
                                                     "seconds": 0.1},
                               "random_removal": {"attempted": 6, "accepted": 3, "repaired": 6, "improving": 0,
                                                  "seconds": 0.2}},
                 "moves": 10, "first_feasible_s": 0.1, "first_objective": 50.0,
                 "pricing": {"enabled": True, "priced": ["contested_removal"], "refreshes": 3, "skipped": 2,
                             "failures": 1, "fallback": True, "seconds": 0.05, "contested": [1, 7]}}
        row = RunResult(case="c", kind=TRAIN, status=OK, message="", objective=45.0, claimed=45.0, seconds=1.0, limit=2,
                        log=f"{alns.MARK} {json.dumps(stats)}")
        found = alns.collect([row], "minimize")
        use = found["summary"]["pricing"]
        self.assertEqual((use["refreshes"], use["skipped"], use["failures"], use["fallbacks"]), (3, 2, 1, 1))
        self.assertEqual((use["priced_moves"]["attempted"], use["unpriced_moves"]["attempted"]), (4, 6))
        self.assertEqual(use["priced_share"], 0.4)
        self.assertIn("fell back to the unpriced search", alns.artifact(found))
        cand = Candidate(solver="x", origin="A3", metrics={"alns": found})
        self.assertEqual(alns.development_row(cand)["pricing"]["priced_moves"]["improving"], 1)
        plain = alns.collect([RunResult(case="c", kind=TRAIN, status=OK, message="", objective=1.0, claimed=1.0,
                                        seconds=1.0, limit=2, log=f'{alns.MARK} {{"moves": 1}}')], "minimize")
        self.assertNotIn("pricing", plain["summary"])  # an ALNS without pricing reports as before
        self.assertIsNone(alns.parse_pricing("x"))


# ----------------------------------------------------------------------------------------- the ablation


def fixture_variants():
    return ablation.five_variants({"body": GREEDY_UMCF}, relaxation={"body": LAGRANGIAN}, hybrid={"body": BODY})


def pricing_log(enabled, operator="contested_removal", failed=False):
    stats = {"operators": {operator: {"attempted": int(enabled and not failed)}},
             "pricing": {"enabled": enabled, "priced": [operator], "refreshes": int(enabled and not failed),
                         "failures": int(failed), "fallback": failed}}
    return f"{alns.MARK} {json.dumps(stats)}"


class AblationTest(unittest.TestCase):
    def test_the_five_variants_on_the_fixtures_separate_each_methods_contribution(self):
        """The rollout acceptance "an ablation separates the value of each method" (FIXTURE results): the unchanged
        greedy parent, the same ALNS operators with fixed weights, adaptive ALNS, Lagrangian relaxation with recovery
        and the price-guided hybrid, on matched development inputs, the seed schedule, one time limit and equal caps."""
        p = umcf()
        cases = [contested(), Case("small_instance", p.public[1].path, 10, TRAIN)]
        seeds = strategy.seed_schedule(strategy.settings(ON["strategy"]) | {"repeats": 2})["variant_seeds"]
        self.assertEqual(seeds, [1, 2])
        variants, missing = fixture_variants()
        self.assertEqual((set(variants), missing), (set(ablation.FIVE), {}))
        self.assertIn("pricing switched off", variants["alns"]["from"])  # no separate ALNS body: the hybrid's, unpriced
        seen = []

        def spy(source, batch, **kw):
            seen.append(([c.name for c in batch], [c.time_limit for c in batch]))
            return engine.evaluate(source, batch, **kw)

        result = ablation.five(variants, cases, slug=p.slug, python=algo_python(), checker=p.checker,
                               direction=p.direction, seeds=seeds, workers=2, evaluate=spy)
        self.assertEqual(result["seeds"], [None, 1, 2])
        self.assertEqual(len(seen), 5 * 3)  # every variant in every round ...
        self.assertTrue(all(names == ["contested", "small_instance"] and limits == [10, 10] for names, limits in seen))
        self.assertEqual(result["caps"]["memory_mb"], engine.MEMORY_MB)  # ... matched inputs, one limit, equal caps
        self.assertEqual(result["incomplete"], [])
        summary = result["summary"]
        for name in ablation.FIVE:
            self.assertEqual(summary[name]["feasibility_rate"], 1.0, name)
            self.assertIsNotNone(summary[name]["seconds"]["max"])  # wall time
            self.assertIsNotNone(summary[name]["peak_mb"])  # memory
            self.assertIsNotNone(summary[name]["output_bytes"])  # output size
        self.assertEqual(summary["parent"]["distribution"]["contested"], {"min": 94.0, "median": 94.0, "max": 94.0,
                                                                         "n": 3})
        for name in ("fixed", "alns", "relaxation", "hybrid"):
            self.assertEqual(summary[name]["distribution"]["contested"]["max"], 45.0, name)  # worst case: optimal
        self.assertEqual(summary["fixed"]["first_feasible_s"]["n"], 6)  # time to first feasible (ALNS_STATS)
        use = summary["hybrid"]["pricing"]  # operator use, priced apart
        self.assertGreater(use["priced_moves"]["attempted"], 0)
        self.assertEqual(summary["alns"]["pricing"]["priced_moves"]["attempted"], 0)  # pricing off: never chosen
        gaps = result["gaps"]  # verified gaps: the enumerated optimum of the contested instance
        self.assertAlmostEqual(gaps["parent"]["optimum"]["max"], 49.0 / 45.0, places=6)
        self.assertEqual({gaps[n]["optimum"]["max"] for n in ("fixed", "alns", "relaxation", "hybrid")}, {0.0})
        # each method's contribution apart, measured on its own matched pairs (FIXTURE results)
        found = result["contributions"]
        self.assertEqual({k: (v["variant"], v["against"]) for k, v in found.items()},
                         {"moves": ("fixed", "parent"), "adaptation": ("alns", "fixed"),
                          "pricing": ("relaxation", "parent"), "combination": ("hybrid", "alns")})
        self.assertEqual({k: v["verdict"] for k, v in found.items()},
                         {"moves": "helps", "adaptation": "no measurable difference", "pricing": "helps",
                          "combination": "no measurable difference"})
        self.assertTrue(all(v["pairs"] == 6 for v in found.values()))
        self.assertAlmostEqual(found["moves"]["mean_score"], (2.0 + 18 / 16) / 2, places=5)  # the score caps at 2
        self.assertEqual(found["moves"]["worst_case"], "small_instance#0")

    def test_each_contribution_is_measured_on_its_own_pair(self):
        """A fake evaluation where every method adds value: parent 100, fixed 95, alns 90, relaxation 92, hybrid 85,
        and the relaxation alone reaches feasibility first."""
        values = {"GREEDY": 100.0, "'adaptive': False": 95.0, "'adaptive': True": 90.0, "LAGRANGE": 92.0, "HYBRID": 85.0}

        def fake(source, batch, **kw):
            if "ALNS_CONFIG.update" in source:
                key = "'adaptive': False" if "'adaptive': False" in source else "'adaptive': True"
            else:
                key = next(k for k in ("GREEDY", "LAGRANGE", "HYBRID") if f"# {k}" in source)
            first = 0.1 if key == "LAGRANGE" else 0.3
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=values[key],
                                     claimed=values[key], seconds=1.0, limit=c.time_limit, first_feasible_s=first,
                                     log=pricing_log(key == "HYBRID"))
                           for c in batch])

        variants, missing = ablation.five_variants({"body": "# GREEDY\n" + GREEDY_UMCF},
                                                   alns_body={"body": "# ALNS\n" + BODY},
                                                   relaxation={"body": "# LAGRANGE\n" + LAGRANGIAN},
                                                   hybrid={"body": "# HYBRID\n" + BODY})
        self.assertEqual(variants["alns"]["from"], "the tested unpriced ALNS body")
        result = ablation.five(variants, [contested(TRAIN)], slug="toyumcf", python="python", checker=None,
                               direction="minimize", seeds=[1], evaluate=fake, missing=missing)
        found = result["contributions"]
        self.assertAlmostEqual(found["moves"]["mean_score"], 100 / 95, places=5)
        self.assertAlmostEqual(found["adaptation"]["mean_score"], 95 / 90, places=5)
        self.assertAlmostEqual(found["pricing"]["mean_score"], 100 / 92, places=5)
        self.assertEqual(found["pricing"]["first_feasible_delta_s"]["mean"], -0.2)
        self.assertEqual(found["combination"]["against"], "alns")  # alns (90) is stronger than relaxation (92)
        self.assertAlmostEqual(found["combination"]["mean_score"], 90 / 85, places=5)
        self.assertEqual({v["verdict"] for v in found.values()}, {"helps"})
        self.assertEqual(found["combination"]["pricing_control"], ablation.PRICE_OFF)
        self.assertTrue(ablation.supports_hybrid(result))

    def test_a_hybrid_must_have_complete_measurements_and_a_gain_from_actual_prices(self):
        from collections import Counter
        from fora import coordinator

        variants, _ = fixture_variants()
        for fault in ("missing", "retry", "fallback", "same objective"):
            calls = Counter()

            def fake(source, batch, **kw):
                if "ALNS_CONFIG.update" in source:
                    name = "fixed" if "'adaptive': False" in source else "alns"
                elif BODY.strip() in source:
                    name = "hybrid"
                else:
                    name = "parent" if GREEDY_UMCF.strip() in source else "relaxation"
                calls[name] += 1
                status = OK
                if fault == "missing" and name == "hybrid" and calls[name] > 1:
                    status = CHECKER_ERROR
                if fault == "retry" and calls[name] == 1:
                    status = {"hybrid": TIMEOUT, "fixed": CHECKER_ERROR}.get(name, OK)
                value = {"fixed": 95, "parent": 100, "alns": 90, "hybrid": 80, "relaxation": 91}[name]
                log = pricing_log(name == "hybrid", failed=fault == "fallback" and name == "hybrid")
                return Report([RunResult(c.name, c.kind, status, "", value if status == OK else None,
                                         None, 1, c.time_limit, log=log) for c in batch])

            if fault == "same objective":
                variants, _ = ablation.five_variants({"body": GREEDY_UMCF}, alns_body={"body": UNPRICED},
                                                     relaxation={"body": LAGRANGIAN}, hybrid={"body": BODY})

            def evaluate(source, batch, **kw):
                report = fake(source, batch, **kw)
                if fault == "same objective" and "ALNS_CONFIG.update" in source and BODY.strip() in source:
                    report.results[0].objective = 80
                return report

            result = ablation.five(variants, [contested()], slug="toy", python="", checker=None,
                                   direction="minimize", seeds=[1, 2], evaluate=evaluate)
            with self.subTest(fault=fault):
                if fault == "missing":
                    self.assertEqual(len(result["incomplete"]), 2)
                if fault == "retry":
                    self.assertEqual(result["superseded"][0]["status"], TIMEOUT)
                answer = result["contributions"]["combination"]
                self.assertNotEqual(answer["verdict"], "helps", answer)
                self.assertIn("why", answer)
                self.assertEqual(answer["mean_score"], 1.125)
                rows = [{"variant": "HR", "blockers": []}]
                coordinator._Run.ablation_blockers(rows, result)
                self.assertTrue(rows[0]["blockers"])

    def test_deadline_stops_batches_retries_and_running_solvers(self):
        variants = {"parent": {"body": GREEDY_UMCF}}
        clock, calls = [0], []

        def fake(source, batch, **kw):
            calls.append(kw["deadline"])
            clock[0] = 4
            return Report([])

        with mock.patch.object(ablation.time, "time", side_effect=lambda: clock[0]), self.assertRaises(BudgetExceeded):
            ablation.five(variants, [contested()], slug="toy", python="", checker=None, direction="minimize",
                          seeds=[1, 2], deadline=3, evaluate=fake)
        self.assertEqual(calls, [3])
        with self.assertRaises(BudgetExceeded):
            engine.evaluate("import time\ntime.sleep(5)\n", [contested(), contested()], slug="toy",
                            python=algo_python(), checker=None, deadline=time.time() + 0.2, workers=1)

    def test_checker_deadline_interrupts_the_study_without_a_solver_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            checker = Path(tmp) / "slow.py"
            checker.write_text("import time\ntime.sleep(5)\n")
            with self.assertRaises(BudgetExceeded):
                engine.check_measured(algo_python(), str(checker), str(CONTESTED), CONTESTED,
                                      deadline=time.time() + 0.2)

    def test_missing_variants_are_named_and_their_questions_unavailable(self):
        variants, missing = ablation.five_variants({"body": GREEDY_UMCF}, alns_body={"body": GREEDY})
        self.assertEqual(set(variants), {"parent"})
        self.assertIn("no valid ALNS layout", missing["alns"])
        self.assertEqual(set(missing), {"fixed", "alns", "relaxation", "hybrid"})
        bad, why = ablation.five_variants({"body": GREEDY_UMCF}, hybrid={"body": UNPRICED})
        self.assertNotIn("hybrid", bad)
        self.assertIn("priced ALNS layout", why["hybrid"])
        self.assertNotIn("alns", bad)  # a body without pricing is no hybrid, so its unpriced search is not derived
        result = ablation.five({"parent": {"body": GREEDY_UMCF}}, [contested(TRAIN)], slug="toyumcf", python="python",
                               checker=None, direction="minimize", missing=missing, evaluate=lambda s, b, **kw: Report([
                                   RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=1.0,
                                             claimed=1.0, seconds=1.0, limit=c.time_limit) for c in b]))
        self.assertEqual({v["verdict"] for v in result["contributions"].values()}, {"unavailable"})
        self.assertEqual(result["unavailable"], missing)

    def test_only_development_cases_and_bounds_only_from_proved_claims(self):
        for kind in (VALIDATION, ADV_VALIDATION, STRESS):
            with self.subTest(kind), self.assertRaises(ValueError):
                ablation.five({"parent": {"body": GREEDY_UMCF}}, [Case("x", str(CONTESTED), 5, kind)],
                              slug="toyumcf", python="python", checker=None, direction="minimize")
        with self.assertRaises(ValueError):  # a scored suite's case under another kind
            ablation.development_only([Case("x", str(CONTESTED), 5, TRAIN, expected={"suite_id": "s1"})])
        self.assertEqual(len(ablation.development_only([contested(), contested(TRAIN)])), 2)
        rows = [{"variant": n, "measured": True, "objective": 50.0, "case": "contested", "bound": 40.0}
                for n in ("relaxation", "hybrid")]
        found = ablation.gaps({"direction": "minimize", "rows": rows}, [contested()],
                              {"relaxation": {"bound_verified": True}, "hybrid": {}})
        self.assertEqual(found["relaxation"]["bound"]["max"], 0.25)  # (50 - 40) / 40: relative to the bound
        self.assertEqual(found["relaxation"]["bound"]["status"], "verified (proved claims)")
        self.assertIn("guidance only", found["hybrid"]["bound"]["status"])
        self.assertAlmostEqual(found["hybrid"]["optimum"]["max"], 5 / 45)
        for sense, wrong in (("minimize", 48.0), ("maximize", 40.0)):
            rows[0]["bound"] = wrong
            found = ablation.gaps({"direction": sense, "rows": rows}, [contested()],
                                  {"relaxation": {"bound_verified": True}})
            self.assertEqual(found["relaxation"]["bound"]["status"], "invalid bound ordering")
        rows[0]["bound"] = 40.0
        unknown = ablation.gaps({"direction": "minimize", "rows": rows}, [],
                                {"relaxation": {"bound_verified": True}})
        self.assertIn("guidance only", unknown["relaxation"]["bound"]["status"])

    def test_a_frozen_record_binds_the_evidence_and_the_nominee(self):
        result = {"rows": [], "seeds": [None, 1]}
        frozen = ablation.frozen(result, {"variant": "HR", "sha256": "f" * 64, "candidate": "c1", "why": "x"},
                                 file="development/incumbent/ablation.json", time=1.0)
        self.assertEqual(frozen["sha256"], ablation.digest(result))
        self.assertEqual(frozen["nominee"], {"variant": "HR", "sha256": "f" * 64, "candidate": "c1"})
        self.assertNotEqual(ablation.digest(result | {"seeds": [None, 2]}), frozen["sha256"])


# ----------------------------------------------------------------------------------------- protocol and runtime


class ProtocolTest(unittest.TestCase):
    def test_the_protocol_binds_the_hybrid_templates(self):
        entry = strategy.protocol_entry(make_ctx(overrides=ON).settings)
        for name in hybrid.TEMPLATES:
            self.assertEqual(len(entry["templates"][f"hybrid_{name}"]), 64)
        self.assertIn("hybrid", entry["disabled"])
        layout = json.loads(strategy.TEMPLATES["alns_layout"])
        self.assertEqual(layout["variants"], ["alns", "hybrid"])
        self.assertEqual(layout["pricing"]["keys"], list(alns.PRICING_KEYS))

    def test_worker_imports_under_python_312(self):
        python = ROOT / ".venv-evolve" / "bin" / "python"
        if not python.exists():
            self.skipTest("no .venv-evolve")
        script = ("from fora import types, engine, llm, safety, evolve_worker, strategy, alns, ablation, relaxation, "
                  "hybrid, evolve_eval\n"
                  f"print(alns.layout(open({str(HERE / 'umcf_hybrid.py')!r}).read(), priced=True)['ok'])\n")
        done = subprocess.run([str(python), "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), "True", done.stderr)


if __name__ == "__main__":
    unittest.main()


# ------------------------------------------------------------------------- placement: plan, line, freeze

KNAPSACK_PRICED = KNAPSACK_ALNS.replace(
    '"acceptance": {"rule": "greedy"}, "restart": 0}',
    '"acceptance": {"rule": "greedy"}, "restart": 0,\n               "pricing": {"enabled": True, "priced": ["drop"], '
    '"share": 0.5, "refresh": {"every": 10, "min_left": 0.2}}}')
HYBRID_SETS = ["strategy.alns=true", "strategy.relaxation=true", "strategy.hybrid=true"]


class WorkPlanTest(unittest.TestCase):
    COMMON = dict(lines=["incumbent", "fresh"], dev=[10, 10], sealed=[10], checks=[10], workers=1, seen=None,
                  finalists=1, cuts={"incumbent": False, "fresh": True}, prepare_s=60.0, build_s=60.0, probe_s=60.0)

    def test_the_launch_plan_reserves_hr_and_the_ablation_and_drops_the_ablation_first(self):
        from fora import track_lines

        relax = {"incumbent": True, "fresh": True}
        before = track_lines.work_plan({}, **self.COMMON, decomposition=relax)
        self.assertEqual(track_lines.work_plan({}, **self.COMMON, decomposition=relax, hybrid=None, ablation=None),
                         before)  # every hybrid switch off: the plan of plan task 12, unchanged
        study = {"rounds": 4, "variants": 6}
        full = track_lines.work_plan({}, **self.COMMON, decomposition=relax, hybrid=relax, ablation=study)
        stage = track_lines.stage_s([10, 10], workers=1)
        for tag in ("incumbent", "fresh"):
            row, old = full["lines"][tag], before["lines"][tag]
            self.assertEqual(row["variants"], old["variants"] + 1)  # HR
            self.assertEqual(row["ablation"], {"reserved": True, "rounds": 4, "variants": 6, "s": round(24 * stage, 1)})
            self.assertAlmostEqual(row["reserve_s"], old["reserve_s"] + track_lines.stage_s([10, 10, 10], workers=1)
                                   + 24 * stage, places=0)
        lean = track_lines.work_plan({}, **self.COMMON, decomposition=relax, hybrid=relax, ablation=study,
                                     level="no-ablation")
        self.assertIsNone(lean["variants_cap"])  # every variant kept ...
        self.assertFalse(lean["lines"]["fresh"]["ablation"]["reserved"])  # ... the ablation dropped first
        self.assertTrue(any("ablation is not reserved" in r for r in lean["reduced"]))
        self.assertLess(lean["minimum_s"], full["minimum_s"])
        self.assertEqual(track_lines.levels_for(["incumbent", "fresh"]), ["full", "variants", "incumbent"])
        self.assertEqual(track_lines.levels_for(["incumbent", "fresh"], ablation=True),
                         ["full", "no-ablation", "variants", "incumbent"])

    def test_selection_on_development_evidence_blocks_an_unproven_hybrid(self):
        from fora import coordinator

        rows = [{"variant": "B", "blockers": []}, {"variant": "H", "blockers": []}, {"variant": "R", "blockers": []},
                {"variant": "HR", "blockers": []}]
        coordinator._Run.ablation_blockers(rows, None)
        self.assertIn("no development ablation ran", rows[3]["blockers"][0])
        study = {"candidates": {"alns": {"variant": "H"}},
                 "contributions": {"moves": {"verdict": "helps"}, "adaptation": {"verdict": "hurts"},
                                   "pricing": {"verdict": "helps"},
                                   "combination": {"verdict": "no measurable difference", "against": "relaxation",
                                                   "mean_score": 1.0, "pairs": 8}}}
        rows = [dict(r, blockers=[]) for r in rows]
        coordinator._Run.ablation_blockers(rows, study)
        self.assertEqual([r["blockers"] for r in rows[:3]], [[], [], []])
        self.assertIn("against the stronger individual method (relaxation)", rows[3]["blockers"][0])
        self.assertEqual(rows[1]["ablation"], {"moves": "helps", "adaptation": "hurts"})
        self.assertEqual(rows[2]["ablation"], {"pricing": "helps"})
        done = dict(study, contributions=dict(study["contributions"], combination={"verdict": "helps"}))
        rows = [dict(r, blockers=[]) for r in rows]
        coordinator._Run.ablation_blockers(rows, done)
        self.assertIn("incomplete", rows[3]["blockers"][0])  # a summary alone cannot qualify HR

    def test_no_ablation_on_an_opened_comparison(self):
        from types import SimpleNamespace

        from fora import coordinator

        final = SimpleNamespace(ctx=SimpleNamespace(settings=SimpleNamespace(run={"paired_final": True})))
        with self.assertRaises(RuntimeError) as caught:
            coordinator._Run.development_ablation(final, "incumbent", {}, [], {}, [contested()])
        self.assertIn("opened comparison", str(caught.exception))


class PairedHybridRunTest(unittest.TestCase):
    """A paired run (tests.test_paired.Paired, the toy knapsack, every parent an ALNS-layout body) with [strategy] alns,
    relaxation and hybrid on and A1's plan selecting hybrid: on both lines of both tracks R is measured, then HR is
    combined from the tested ALNS body and the approved prices, the five-variant ablation runs on development cases with
    the seed schedule, its time is in the launch plan, the nominee is selected on it and frozen with its digest."""

    def run_paired(self, sets=HYBRID_SETS, selected="hybrid"):
        from fora import tracks
        from fora.agents import a1_formulation as a1
        from tests import test_coord_flow as flow
        from tests import test_paired as tp
        from tests.test_strategy_plan import harness_plan

        body = mock.patch.object(tp, "BODY", KNAPSACK_ALNS)
        body.start()
        self.addCleanup(body.stop)
        original = tp.Paired.evaluate

        def evaluate(harness, source, cases, *, deadline=None, **kwargs):
            report = original(harness, source, cases, **kwargs)
            if tp.tag_of(source).startswith("hr-"):
                priced = "ALNS_CONFIG.update" not in source
                for row in report.results:
                    row.log = pricing_log(priced, "drop")
                    if not priced:
                        row.objective = 11.0
            return report

        evaluator = mock.patch.object(tp.Paired, "evaluate", evaluate)
        evaluator.start()
        self.addCleanup(evaluator.stop)
        h = tp.Paired(self, sets=list(sets))
        h.seed_incumbent("inc")
        h.values.update({"relax": 12.0, "hr": 13.0, "inc-h": 11.0, "opus-author-m1-h": 11.0, "gpt-author-m1-h": 11.0})
        plan = harness_plan(selected)
        seen = {"combine": [], "integrate": [], "evolve": []}

        def formulate(problem, ctx):
            ctx.ask("a1", [{"role": "user", "content": "formulate"}])
            f = flow.formulation(1)
            f.methods[0].strategy = dict(plan)
            return f

        def propose(problem, formulation, baseline, ctx, *, strategy, out_dir, attempts=2):
            ctx.ask("a4:decomposition", [{"role": "user", "content": "propose"}])
            data = {"sense": "maximize", "retained": [], "claims": [],
                    "coupling": [{"requirement": "R1", "orientation": "<=", "expression": "sum_i w_i x_i <= C",
                                  "multiplier": "nonnegative"}],
                    "feasible_set": "every item chosen or not", "subproblems": [
                        {"name": "item i", "decomposes_by": "item", "method": "choose when the priced value is positive",
                         "accuracy": "exact", "pool": "full"}],
                    "recovery": {"algorithm": ["repair"], "description": "drop the least dense items until R1 holds",
                                 "keeps_best": True},
                    "steps": {"initial": "zero price on the capacity", "rule": "lambda <- max(0, lambda + t g)",
                              "bounded": "t = 1/(1+k) / max(1, |g|)", "gap_based": False},
                    "stop": ["time", "numeric"], "argument": ""}
            proposal = R.parse_proposal(data, direction="maximize", requirements={"R1": "constraint"}, coupling=["R1"])
            return a4.proposal_record(proposal, parent=baseline, selection=strategy, program=None,
                                      author={"role": "a4", "models": tracks.models_used(ctx.run_dir, ["a4"])})

        def judge(problem, kit, formulation, record, found, ctx):
            from fora.types import PASS, Review

            ctx.ask("a5:decomposition", [{"role": "user", "content": "review"}])
            return Review("C4", PASS, f"decomposition {record['sha256'][:12]}", untested=["x binary"],
                          evidence={"verdict": {"guidance": "acceptable", "verdict": "none", "covered": True, "gaps": [],
                                                "assumptions": ["x binary"]}, "claims": "none"})

        def bound(record) -> dict:
            return {"sha256": record["sha256"], "version": record["version"], "proof": record["proof"], "claims": [],
                    "removed": [], "review": record.get("review")}

        def integrate(problem, formulation, parent, record, ctx, gate=()):
            ctx.ask("a2:decomposition", [{"role": "user", "content": "integrate"}])
            seen["integrate"].append(record["sha256"])
            return Candidate(solver=tp.tagged(f"relax-{tp.tag_of(parent.solver)}-{ctx.run_dir.name}"), origin="A2+A4",
                             method=parent.method, parent=parent.id, metrics={"decomposition": bound(record)})

        def combine(problem, formulation, base, record, ctx, gate=()):
            ctx.ask("a2:hybrid", [{"role": "user", "content": "combine"}])
            measured = sorted(p.name for p in ctx.run_dir.glob("solutions/*/dev-*.json"))
            seen["combine"].append((ctx.run_dir.name, tp.tag_of(base.solver), measured))
            code = f"# TAG:hr-{tp.tag_of(base.solver)}-{ctx.run_dir.name}\n" + KNAPSACK_PRICED
            return Candidate(solver=code, origin="A2+A4", method=base.method, parent=base.id,
                             metrics={"decomposition": bound(record), "hybrid": hybrid.record(base, record, code),
                                      "strategy": {"variant": "hybrid", "plan": dict(plan)}})

        def evolve(problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
                   start_level=None, **kw):  # the harness's A3, which takes no strategy= (enabled runs pass one)
            seen["evolve"].append(dict(kw))
            return h.evolve(problem, baseline, f, train, refs, ctx, out_dir=out_dir, iterations=iterations, top=top,
                            seed_offset=seed_offset, start_level=start_level)

        with mock.patch.object(a1, "formulate", side_effect=formulate), \
                mock.patch.object(a3, "evolve", side_effect=evolve), \
                mock.patch.object(a4, "propose_decomposition", side_effect=propose), \
                mock.patch.object(a5, "review_decomposition", side_effect=judge), \
                mock.patch.object(a2, "integrate_decomposition", side_effect=integrate), \
                mock.patch.object(a2, "integrate_hybrid", side_effect=combine):
            record = h.run()
        return h, record, seen

    def test_hr_after_its_parts_then_the_ablation_selects_and_freezes_the_nominee(self):
        from tests import test_paired as tp

        h, record, seen = self.run_paired()
        budget = json.loads((h.run_dir / "budget.json").read_text())
        work = budget["work"]
        self.assertIn(work["level"], ("full", "no-ablation"))
        self.assertEqual(work["levels"][0]["level"], "full")
        for tag in ("incumbent", "fresh"):  # the ablation's time is in the launch plan
            self.assertEqual(work["lines"][tag]["ablation"]["rounds"], 4)  # round 0 + [strategy] repeats (3)
            self.assertEqual(work["lines"][tag]["ablation"]["variants"], 6)
            self.assertEqual(work["lines"][tag]["ablation"]["reserved"], work["level"] == "full")
        # HR only after its parts were measured in the same comparison
        self.assertEqual(len(seen["combine"]), 4, seen["combine"])
        for _run, base_tag, measured in seen["combine"]:
            line = "incumbent" if base_tag.startswith("inc") else "fresh"
            self.assertIn(f"dev-{line}-R.json", measured)
            self.assertIn(f"dev-{line}-H.json", measured)
            self.assertNotIn(f"dev-{line}-HR.json", measured)
            self.assertIn("-h-", base_tag)  # the tested ALNS body is A3's best
        for track in tp.NAMES:
            state = h.state(track)
            for tag, line in state["paired"]["lines"].items():
                variants = {v["variant"]: v for v in line.get("variants") or []}
                self.assertTrue(variants["R"].get("candidate") and variants["HR"].get("candidate"), variants)
                self.assertEqual(variants["HR"]["blockers"], [])
                self.assertEqual(variants["HR"]["ablation"], {"combination": "helps"})
                study = line["ablation"]
                self.assertTrue(study["ran"])
                self.assertEqual(study["seeds"], [None, 1, 2, 3])  # the [strategy] seed schedule
                self.assertEqual(study["variants"], {"parent": "B", "fixed": "H", "alns": "H", "relaxation": "R",
                                                     "hybrid": "HR", "hybrid_unpriced": "HR"})
                self.assertEqual({k: c["verdict"] for k, c in study["contributions"].items()},
                                 {"moves": "helps", "adaptation": "no measurable difference", "pricing": "helps",
                                  "combination": "helps"})
                self.assertEqual(study["contributions"]["combination"]["against"], "relaxation")
                saved = json.loads((h.run_dir / track / study["file"]).read_text())
                self.assertEqual(ablation.digest(saved), study["sha256"])
                self.assertEqual(set(saved["cases"]), set(study["cases"]))
                self.assertFalse(any(name.startswith(("val-", "adv-")) or "-val-" in name or "-adv-" in name
                                     for name in saved["cases"]))  # development cases only
                self.assertEqual(saved["seeds"], [None, 1, 2, 3])
                self.assertEqual(len({tuple(o) for o in saved["order"]}), 2)  # alternating order by round
                frozen = study["frozen"]
                self.assertEqual(frozen["sha256"], study["sha256"])
                nominee = line["nominee"]
                self.assertEqual((nominee["variant"], frozen["nominee"]["variant"]), ("HR", "HR"))
                self.assertEqual(frozen["nominee"]["sha256"], nominee["sha256"])
                self.assertEqual(nominee["ablation"], {"file": study["file"], "sha256": study["sha256"]})
                binding = json.loads((h.run_dir / track / nominee["review_record"]).with_suffix(".binding.json")
                                     .read_text())
                self.assertEqual((binding["checkpoint"], binding["decision"]), ("C3", "PASS"))
                self.assertTrue(binding["proposal_sha256"])  # bound to the approved proposal like R
                self.assertEqual(binding["ablation_sha256"], study["sha256"])
        self.assertEqual([e for e in record.get("held") or [] if e.get("variant") == "HR"], [])  # finalize admits HR
        self.assertEqual(list((h.run_dir / "final").rglob("ablation.json")), [])  # never an ablation at finalize

    def test_finalize_requires_the_exact_frozen_evidence_in_the_c3_binding(self):
        from fora import paired
        from tests import test_paired as tp

        h, _record, _seen = self.run_paired()
        track = tp.NAMES[0]
        folder, rec = h.run_dir / track, h.state(track)["paired"]
        nominee = next(row for row in rec["nominees"] if row["variant"] == "HR")
        frozen = nominee["ablation"]
        path = folder / frozen["file"]

        def reasons(entry):
            return paired.check_nominee(folder, entry, pin=h.pin, settings=h.settings(track), track_rec=rec)

        self.assertEqual(reasons(nominee), [])
        self.assertIn("missing or changed", " ".join(reasons(dict(nominee, ablation=None))))
        changed = json.loads(path.read_text()) | {"margin": 0.0, "modified": True}
        path.write_text(json.dumps(changed))
        self.assertIn("missing or changed", " ".join(reasons(nominee)))
        altered = dict(nominee, ablation=dict(frozen, sha256=ablation.digest(changed)))
        self.assertIn("bound to these bytes", " ".join(reasons(altered)))

    def test_without_ablation_evidence_the_hybrid_is_not_nominated(self):
        from tests import test_paired as tp

        with mock.patch.object(ablation, "five", side_effect=ValueError("the evaluator broke")):
            h, _record, seen = self.run_paired()
        self.assertEqual(len(seen["combine"]), 4)  # HR was still built and measured ...
        for track in tp.NAMES:
            for line in h.state(track)["paired"]["lines"].values():
                self.assertEqual(line["ablation"]["ran"], False)
                self.assertIn("the ablation failed: ValueError", line["ablation"]["why"])
                self.assertNotIn("frozen", line["ablation"])
                hr = next(v for v in line["variants"] if v["variant"] == "HR")
                self.assertIn("no development ablation ran", hr["blockers"][0])  # ... but never nominated
                self.assertEqual(line["nominee"]["variant"], "R")  # the stronger individual method stands

    def test_with_the_hybrid_switch_off_there_is_no_hr_and_no_ablation(self):
        from tests import test_paired as tp

        h, _record, seen = self.run_paired(sets=["strategy.alns=true", "strategy.relaxation=true"],
                                           selected="decomposition")
        self.assertEqual(seen["combine"], [])
        work = json.loads((h.run_dir / "budget.json").read_text())["work"]
        self.assertFalse(any("ablation" in row for row in work["lines"].values()))
        self.assertNotIn("no-ablation", [t["level"] for t in work["levels"]])
        for track in tp.NAMES:
            for line in h.state(track)["paired"]["lines"].values():
                self.assertNotIn("ablation", line)
                self.assertNotIn("HR", {v["variant"] for v in line.get("variants") or []})
                self.assertNotIn("ablation", line.get("nominee") or {})
