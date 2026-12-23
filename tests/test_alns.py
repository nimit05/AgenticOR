"""Plan task 11: feasibility-first adaptive large neighbourhood search (fora.alns, fora.ablation). Offline: fake model
replies, fake clocks, and a hand-written reference ALNS solver (tests/fixtures/alns/pdp_alns.py, a TEST ASSET) on the
toy pickup-and-delivery fixtures tests/fixtures/problems/toypdp (minimize) and toypdpmax (maximize).

    starter/.venv/bin/python -B -m unittest tests.test_alns -v
"""

import copy
import importlib.util
import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import ablation, alns, engine, evolve_eval, evolve_store, problem, safety, selection, strategy
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.types import HOST_SLEPT, INFEASIBLE, OK, TRAIN, Candidate, Case, Report, RunResult
from tests.support import FIXTURES, ROOT, Script, algo_python, make_ctx, toy_problem
from tests.test_a1a2_samples import GREEDY, a2_reply
from tests.test_strategy_plan import ALL, ALNS, ON, legacy, planned

FIXTURE = FIXTURES / "alns" / "pdp_alns.py"
BODY = FIXTURE.read_text()
PDP, PDP_MAX = FIXTURES / "problems" / "toypdp", FIXTURES / "problems" / "toypdpmax"


def pdp(name: str = "toypdp"):
    return problem.load(FIXTURES / "problems" / name)


def instance(name: str, folder: Path = PDP) -> Path:
    return folder / "instances" / f"{name}.json"


def case(name: str, folder: Path = PDP, limit: int = 2, kind: str = TRAIN) -> Case:
    return Case(name, str(instance(name, folder)), limit, kind)


def load_body(code: str = BODY):
    """The fixture body as a module, in this process (for a fake clock and the incremental-check helpers)."""
    spec = importlib.util.spec_from_loader("pdp_alns_under_test", loader=None)
    module = importlib.util.module_from_spec(spec)
    exec(compile(code, str(FIXTURE), "exec"), module.__dict__)  # noqa: S102 - a test asset, not generated code
    return module


def with_tail(code: str) -> str:
    """A fixture variant: module-level code appended after the body (before the loader)."""
    return BODY.rstrip() + "\n\n\n" + code.strip() + "\n"


def configured_body(**config) -> str:
    """The fixture with ALNS_CONFIG values changed IN THE BODY (a release program of that body sees them too)."""
    out = BODY
    for key, value in config.items():
        old = f'    "{key}": '
        start = out.index(old)
        end = out.index(",\n", start)
        out = out[:start] + old + repr(value) + out[end:]
    return out


def run(source: str, cases: list[Case], folder: Path = PDP, workers: int = 2) -> Report:
    p = problem.load(folder)
    return engine.evaluate(source, cases, slug=p.slug, python=algo_python(), checker=p.checker, workers=workers)


class FakeClock:
    """time.monotonic for the fixture in this process: advances a fixed step at every reading."""

    def __init__(self, step: float = 0.0004):
        self.now, self.step = 0.0, step

    def monotonic(self) -> float:
        self.now += self.step
        return self.now


def solve_with_clock(module, data: dict, limit: int = 2, seed: int = 0, step: float = 0.0004) -> dict:
    module.time = FakeClock(step)
    module._START = 0.0
    return module.solve(copy.deepcopy(data), limit, seed=seed)


def checked(folder: Path, name: str, solution: dict) -> tuple[str, str, float | None]:
    """The published fixture checker's verdict on `solution`."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "solution.json"
        path.write_text(json.dumps(solution))
        return engine.check(algo_python(), pdp(folder.name).checker, str(instance(name, folder)), path)


KNAPSACK_ALNS = '''import time
_START = time.monotonic()

import random

ALNS_STATS = {}


def _valid(chosen, items, capacity):
    return len(set(chosen)) == len(chosen) and all(i in items for i in chosen) and \\
        sum(items[i]["weight"] for i in chosen) <= capacity


def _objective(chosen, items):
    return sum(items[i]["value"] for i in chosen)


# EVOLVE-BLOCK-START
ALNS_CONFIG = {"adaptive": True, "weights": {"drop": 1.0, "fill": 1.0}, "floor": 0.1, "reaction": 0.3,
               "decay": 0.8, "segment": 10, "remove": [0.1, 0.5], "acceptance": {"rule": "greedy"}, "restart": 0}


def drop(chosen, rng):
    keep = list(chosen)
    if keep:
        keep.pop(rng.randrange(len(keep)))
    return keep


def fill(keep, items, capacity):
    out, load = list(keep), sum(items[i]["weight"] for i in keep)
    for i in sorted(items, key=lambda i: -items[i]["value"] / max(items[i]["weight"], 1)):
        if i not in out and load + items[i]["weight"] <= capacity:
            out.append(i)
            load += items[i]["weight"]
    return out
# EVOLVE-BLOCK-END


def solve(instance, time_limit_s, seed=0):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    items = {it["id"]: it for it in instance["items"]}
    capacity = instance["capacity"]
    rng = random.Random(seed)
    ALNS_STATS.clear()
    ALNS_STATS.update(operators={n: {"attempted": 0, "accepted": 0, "repaired": 0, "improving": 0, "seconds": 0.0}
                                 for n in ALNS_CONFIG["weights"]}, first_feasible_s=None, first_objective=None,
                      best_objective=None, last_improvement_s=None, moves=0, restarts=0, drift=0)
    best = []
    for _ in range(50):
        if time.monotonic() > deadline:
            break
        ALNS_STATS["moves"] += 1
        trial = fill(drop(best, rng), items, capacity)
        if _valid(trial, items, capacity) and _objective(trial, items) > _objective(best, items):
            best = list(trial)
    return {"objective_value": float(_objective(best, items)), "chosen": best}
'''


# ------------------------------------------------------------------------------------------------- layout


class LayoutTest(unittest.TestCase):
    def test_the_reference_fixture_follows_the_contract_and_the_safety_rules(self):
        safety.check(BODY)  # the framework's allowlist
        self.assertTrue(safety.imports(BODY) <= {"time", "math", "random"})  # no fora, no ALNS package
        self.assertTrue(strategy.boundaries(BODY)["safe"])
        found = alns.layout(BODY)
        self.assertTrue(found["ok"], found["problems"])
        self.assertTrue(found["control"])  # equal initial weights: the equal-weight control
        self.assertTrue(found["seeded"])
        self.assertEqual(found["operators"], ["bottleneck_removal", "greedy_repair", "random_removal",
                                              "regret_repair", "related_removal", "worst_removal"])
        self.assertEqual(alns.gaps(BODY), [])
        self.assertTrue(alns.layout(KNAPSACK_ALNS)["ok"], alns.layout(KNAPSACK_ALNS)["problems"])
        safety.check(KNAPSACK_ALNS)

    def test_layout_problems_are_named(self):
        moved = BODY.replace("# EVOLVE-BLOCK-START\nALNS_CONFIG = {", "ALNS_CONFIG = {", 1).replace(
            '    "max_moves": 0,\n}\n', '    "max_moves": 0,\n}\n# EVOLVE-BLOCK-START\n', 1)
        cases = {
            "outside every EVOLVE-BLOCK": moved,
            "no module-level ALNS_CONFIG": BODY.replace("ALNS_CONFIG = {", "SETTINGS = {").replace("ALNS_CONFIG", "SETTINGS"),
            "dict literal": BODY.replace('"floor": 0.05,', '"floor": FLOOR,').replace("ALNS_STATS = {}", "ALNS_STATS = {}\nFLOOR = 0.05"),
            "misses the key(s) ['decay']": BODY.replace('    "decay": 0.8,\n', ""),
            '"floor"': configured_body(floor=1.5),
            '"segment"': configured_body(segment=0),
            '"remove"': configured_body(remove=[0.5, 0.1]),
            '"acceptance"': configured_body(acceptance={"kind": "greedy"}),
            '"adaptive"': configured_body(adaptive=1),
            "no module-level ALNS_STATS": BODY.replace("ALNS_STATS = {}\n", "").replace("ALNS_STATS", "STATISTICS"),
            "ALNS_STATS is inside": BODY.replace("ALNS_STATS = {}\n", "").replace(
                "# EVOLVE-BLOCK-START\n", "# EVOLVE-BLOCK-START\nALNS_STATS = {}\n", 1),
            "takes no `seed`": BODY.replace("def solve(instance, time_limit_s, seed=0):", "def solve(instance, time_limit_s):")
            .replace("random.Random(seed)", "random.Random(0)"),
            "prints": with_tail('def _report():\n    print("operators", ALNS_STATS)'),
            "FORA_ALNS_STATS": with_tail('MARKER = "' + alns.MARK + '"'),
            "assigned 2 times": with_tail("ALNS_CONFIG = dict(ALNS_CONFIG)"),
            "does not parse": "def solve(:\n",
        }
        for fragment, code in cases.items():
            with self.subTest(fragment):
                found = alns.layout(code)
                self.assertFalse(found["ok"])
                self.assertTrue(any(fragment in p for p in found["problems"]), found["problems"])
                self.assertTrue(any(fragment in g for g in alns.gaps(code)))

    def test_unequal_initial_weights_are_no_control_and_an_a2_gap(self):
        tuned = BODY.replace('"greedy_repair": 1.0', '"greedy_repair": 2.5')
        found = alns.layout(tuned)
        self.assertTrue(found["ok"])  # a legitimate A3 child ...
        self.assertFalse(found["control"])  # ... but not the equal-weight control
        self.assertTrue(any("must all be equal" in g for g in alns.gaps(tuned)))  # A2 writes the control


# ----------------------------------------------------------------------------------------------------- A2


class A2ContractTest(unittest.TestCase):
    def tearDown(self):
        from fora import llm

        llm.set_responder(None)

    def test_an_alns_build_gets_the_contract_and_its_layout_gaps_go_back_to_a2(self):
        f = planned("alns")
        fake = Script({"a2": [a2_reply(GREEDY), a2_reply(KNAPSACK_ALNS)]})
        ctx = make_ctx(fake, overrides=ALNS)
        cand = a2.build(toy_problem(), f, f.methods[0], ctx)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn(alns.A2_CONTRACT, prompt)
        self.assertLess(prompt.index("Rules for this strategy"), prompt.index("ALNS CONTRACT"))
        for point in ("BEST PARTIAL", "Feasibility first", "LINKED decisions", "acceptance rule", "drift",
                      "Print nothing", "equal-weight control", "ALNS_STATS = {}"):
            self.assertIn(point, alns.A2_CONTRACT)
        self.assertEqual([r[0] for r in fake.requests], ["a2:build", "a2:fix"])
        fix = fake.requests[1][1][-1]["content"]
        self.assertIn("ALNS layout (contract point E): no module-level ALNS_CONFIG", fix)
        self.assertEqual(cand.solver.strip(), KNAPSACK_ALNS.strip())
        self.assertEqual(cand.metrics["gaps"], [])
        self.assertEqual(cand.metrics["strategy"]["variant"], "alns")

    def test_other_variants_and_a_disabled_alns_switch_get_neither(self):
        for overrides, f in ((ALL, planned("local-search")), (ON, planned("alns"))):
            with self.subTest(overrides=overrides, selected=f.methods[0].strategy["selected"]):
                fake = Script({"a2": [a2_reply(GREEDY)]})
                ctx = make_ctx(fake, overrides=overrides)
                cand = a2.build(toy_problem(), f, f.methods[0], ctx)
                prompt = fake.requests[0][1][-1]["content"]
                self.assertIn("Rules for this strategy", prompt)  # the plan still reaches A2 ...
                self.assertNotIn("ALNS CONTRACT", prompt)  # ... without the ALNS contract
                self.assertEqual(len(fake.requests), 1)  # no layout gap
                self.assertFalse(any("ALNS" in g for g in cand.metrics["gaps"]))


# ----------------------------------------------------------------------------------------------------- A3


class A3EvolutionTest(unittest.TestCase):
    def setUp(self):
        self.problem = toy_problem()
        self.cases = [Case(c.name, c.path, 2, kind=TRAIN) for c in self.problem.public]
        self.ctx = make_ctx(overrides=ALL)

    def job(self, f, base, sel):
        return a3.build_job(self.problem, base, f, self.cases, {}, self.ctx, out_dir=self.ctx.run_dir / "evo",
                            iterations=4, top=2, max_calls=4, strategy=sel)

    def test_an_alns_search_gets_the_reward_rules_in_every_level_and_the_diagnostics_switch(self):
        base = Candidate(solver=BODY, origin="A2", method="greedy-ratio", formulation_version=1)
        f = planned("alns")
        sel = strategy.select(base, [f], self.ctx.settings)
        self.assertEqual(sel["variant"], "alns")
        job = self.job(f, base, sel)
        for phase in job["phases"]:
            self.assertIn("# Adaptive large neighbourhood search (variant alns)", phase["system"])
            self.assertIn("equal-weight control", phase["system"])
        for rule in ("feasibility progress", "direction-correct improvement per unit time", "exploration floor",
                     "discount stale", "reset the weights"):
            self.assertIn(rule, alns.A3_EVOLUTION)
        section = job["strategy"]["alns"]
        self.assertTrue(section["diagnostics"])
        self.assertTrue(alns.wanted(job))
        self.assertEqual(section["phases"], ["parameters", "components", "strategy"])
        self.assertEqual((section["layout"]["ok"], section["layout"]["control"]), (True, True))
        self.assertEqual(section["control"], "equal initial weights")
        self.assertEqual(job["strategy"]["configuration"]["phases"], ["components", "strategy"])  # the plan's levels
        self.assertEqual(job["max_calls"], 4)  # existing role and call limit

    def test_other_searches_get_no_alns_rules(self):
        base = Candidate(solver=GREEDY, origin="A2", method="greedy-ratio", formulation_version=1)
        f = planned("local-search")
        job = self.job(f, base, strategy.select(base, [f], self.ctx.settings))
        self.assertNotIn("alns", job["strategy"])
        self.assertFalse(alns.wanted(job))
        self.assertFalse(any("Adaptive large neighbourhood" in p["system"] for p in job["phases"]))
        control = self.job(f, base, None)
        self.assertFalse(alns.wanted(control))
        self.assertFalse(any("Adaptive large neighbourhood" in p["system"] for p in control["phases"]))

    def test_evolved_candidates_carry_their_development_diagnostics(self):
        base = Candidate(solver=BODY, origin="A2", method="greedy-ratio", formulation_version=1)
        f = planned("alns")
        sel = strategy.select(base, [f], self.ctx.settings)
        job = self.job(f, base, sel)
        found = {"version": 1, "cases": {}, "summary": alns.summarize([])}
        result = {"seed": {"metrics": {"combined_score": 1.0}}, "status": "done", "programs": [
            {"code": BODY.replace('"reaction": 0.3', '"reaction": 0.5'), "digest": "d1",
             "metrics": {"combined_score": 1.2}, "phase": "parameters", "alns": found}]}
        picked = a3.select(result, base, 3, strategy=a3.strategy_record(job, sel))
        self.assertEqual(picked[0].metrics["alns"], found)
        self.assertTrue(picked[0].metrics["strategy"]["alns"]["diagnostics"])
        self.assertNotIn("alns", a3.select(result, base, 3)[0].metrics)  # the control's select records nothing


# ------------------------------------------------------------------------------------------ diagnostics


class DevelopmentProgramTest(unittest.TestCase):
    def test_the_tail_and_the_override_exist_only_in_development_programs(self):
        released = engine.compose(BODY)
        self.assertNotIn(alns.MARK, released)
        self.assertNotIn(alns.CONFIG + ".update", released)
        developed = alns.develop(released)
        self.assertTrue(developed.startswith(released))  # the same bytes, then the tail
        self.assertIn(alns.MARK, developed[len(released):])
        self.assertEqual(alns.develop(developed), developed)
        self.assertEqual(alns.develop(BODY), BODY)  # a body has no loader: unchanged
        self.assertEqual(alns.develop(engine.compose(BODY, loader="legacy-1")), engine.compose(BODY, loader="legacy-1"))
        seeded = alns.develop(engine.seeded(released, 7))
        self.assertIn("seed=7)", seeded)
        self.assertIn(alns.MARK, seeded)
        fixed = alns.configured(released, {"adaptive": False, "weights": {"a": 1.0}})
        self.assertIn("ALNS_CONFIG.update({'adaptive': False, 'weights': {'a': 1.0}})", fixed)
        self.assertLess(fixed.index("ALNS_CONFIG.update"), fixed.index(engine.MAIN_GUARD))
        self.assertEqual(engine.loader_of(fixed), "current")
        self.assertEqual(alns.configured(released, None), released)
        for bad in ({"adaptive": object()}, {"x": float("nan")}, [("adaptive", False)]):
            with self.assertRaises(ValueError):
                alns.configured(released, bad)
        with self.assertRaises(ValueError):
            alns.configured(BODY, {"adaptive": False})

    def test_the_tail_never_changes_the_answer_and_never_raises(self):
        body = configured_body(max_moves=300)  # deterministic: stops after 300 moves, far before the deadline
        cases = [case("tight_instance")]
        released, developed = run(engine.compose(body), cases), run(alns.develop(engine.compose(body)), cases)
        self.assertTrue(released.all_ok() and developed.all_ok(), (released.summary(), developed.summary()))
        self.assertEqual(released.results[0].output_sha256, developed.results[0].output_sha256)  # byte for byte
        self.assertNotIn(alns.MARK, released.results[0].log)  # the submitted program prints nothing
        self.assertIsNone(alns.diagnostics_of(released.results[0]))
        stats = alns.diagnostics_of(developed.results[0])
        self.assertEqual(stats["moves"], 300)
        # a body whose statistics cannot be serialized or are far too large: the run still answers and exits 0
        odd = with_tail("class _Odd:\n    pass\n\n\nALNS_STATS['odd'] = {_Odd(), 1}\n")
        huge = with_tail("_SOLVE = solve\n\n\ndef solve(instance, time_limit_s, seed=0):\n    out = _SOLVE(instance, "
                         "time_limit_s, seed)\n    ALNS_STATS['operators'].update({f'operator_{k}': {'attempted': k, "
                         "'accepted': k, 'repaired': k, 'improving': k, 'seconds': 0.123456} for k in range(400)})\n"
                         "    ALNS_STATS['first_feasible_s'] = float('inf')\n    return out\n")
        report = run(alns.develop(engine.compose(configured_body(max_moves=50))), [case("tiny_instance")])
        self.assertTrue(report.all_ok())
        for variant in (odd, huge):
            row = run(alns.develop(engine.compose(variant.replace('"max_moves": 0', '"max_moves": 50'))),
                      [case("tiny_instance")], workers=1).results[0]
            self.assertEqual((row.status, row.exit_code), (OK, 0), row.log)
            line = next(x for x in row.log.splitlines() if x.startswith(alns.MARK))
            self.assertLessEqual(len(line), len(alns.MARK) + 1 + alns.STATS_CHARS)
            stats = alns.diagnostics_of(row)
            self.assertIsNotNone(stats)
            self.assertIsNone(stats["first_feasible_s"] if variant is huge else None)
        self.assertTrue(alns.diagnostics_of(row).get("truncated"))

    def test_parsing_is_defensive(self):
        def row(log):
            return RunResult(case="c", kind=TRAIN, status=OK, message="", objective=1.0, claimed=1.0, seconds=1.0,
                             limit=2, log=log)

        self.assertIsNone(alns.diagnostics_of(row("FORA_ALNS_STATS {not json")))
        self.assertIsNone(alns.diagnostics_of(row("nothing here")))
        stats = alns.diagnostics_of(row('x\nFORA_ALNS_STATS {"operators": {"a": {"attempted": -3, "seconds": "x"}}, '
                                        '"moves": 2.0, "first_feasible_s": true}'))
        self.assertEqual(stats["operators"]["a"], {"attempted": 0, "accepted": 0, "repaired": 0, "improving": 0,
                                                   "seconds": 0.0})
        self.assertEqual((stats["moves"], stats["first_feasible_s"]), (2, None))
        self.assertEqual(alns.improvement(10.0, 8.0, "minimize"), 0.2)
        self.assertEqual(alns.improvement(10.0, 12.0, "maximize"), 0.2)
        self.assertEqual(alns.improvement(10.0, 12.0, "minimize"), -0.2)
        self.assertIsNone(alns.improvement(None, 3.0, "minimize"))


class EvaluatorTest(unittest.TestCase):
    """fora.evolve_eval: an alns A3 job's full evaluations run the development program and keep the diagnostics; every
    other job runs exactly engine.compose(...)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-alns-eval-"))
        p = pdp()
        self.job = {"mode": "solver", "slug": p.slug, "direction": p.direction, "python": algo_python(),
                    "checker": p.checker, "cases": [case("tiny_instance").to_dict(), case("tight_instance").to_dict()],
                    "references": {}, "workers": 2, "seed_program": BODY, "fixed_strengthening": None,
                    "out": str(self.tmp), "screen": {"enabled": False}}

    def test_an_alns_job_collects_diagnostics_into_the_record_and_the_artifact(self):
        job = self.job | {"strategy": {"variant": "alns", "alns": alns.job_section({"variant": "alns"}, BODY, [])}}
        metrics, artifacts, extra = evolve_eval.evaluate_solver(job, BODY)
        self.assertEqual(metrics["feasible"], 1.0)
        found = extra["alns"]
        self.assertEqual(set(found["cases"]), {"tiny_instance", "tight_instance"})
        tight = found["cases"]["tight_instance"]
        self.assertGreater(tight["first_feasible_s"], 0.0)  # time to the first feasible answer ...
        self.assertGreaterEqual(tight["improvement"], 0.0)  # ... recorded apart from the improvement after it
        self.assertLessEqual(tight["final_objective"], tight["first_objective"])  # minimize
        self.assertIn("first feasible at", artifacts["alns"])
        self.assertIn("greedy_repair:", artifacts["alns"])
        record = evolve_store.save_eval(self.tmp, BODY, metrics, artifacts, "parameters", extra)
        summary = evolve_store.summary(self.tmp, job, status="done", phases=[])
        self.assertEqual(summary["programs"][0]["alns"], record["alns"])

    def test_a_child_that_breaks_its_parents_layout_is_rejected_before_running(self):
        """A3 evolves inside the blocks only, but there it could add a print (diagnostics in the submitted solution) or
        drop the exploration floor: such a child is rejected like unsafe code, before any run."""
        job = self.job | {"strategy": {"variant": "alns", "alns": alns.job_section({"variant": "alns"}, BODY, [])}}
        printing = BODY.replace("    total = sum(weights[n] for n in names) or 1.0\n",
                                "    total = sum(weights[n] for n in names) or 1.0\n    print('weights', weights)\n")
        for child, fragment in ((printing, "prints"), (configured_body(floor=0.0), '"floor"'),
                                (BODY.replace('    "segment": 20,\n', ""), "segment")):
            with self.subTest(fragment), mock.patch.object(engine, "evaluate") as never:
                metrics, artifacts, extra = evolve_eval.evaluate_solver(job, child)
                never.assert_not_called()
                self.assertEqual(metrics["combined_score"], 0.0)
                self.assertIn("Rejected before running", artifacts["alns_layout"])
                self.assertIn(fragment, artifacts["alns_layout"])
        # a parent without a valid layout (a migrated control) does not hold its children to one
        loose = self.job | {"strategy": {"variant": "alns", "alns": alns.job_section({"variant": "alns"}, GREEDY, [])}}
        with mock.patch.object(engine, "evaluate", return_value=Report([])) as ran:
            evolve_eval.evaluate_solver(loose, printing)
            self.assertTrue(ran.called)

    def test_every_other_job_runs_the_released_program(self):
        seen = []

        def fake(source, cases, **kw):
            seen.append(source)
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=1.0, claimed=1.0,
                                     seconds=0.1, limit=c.time_limit) for c in cases])

        with mock.patch.object(engine, "evaluate", side_effect=fake):
            for job in (self.job, self.job | {"strategy": {"variant": "local-search"}}):
                metrics, artifacts, extra = evolve_eval.evaluate_solver(job, BODY)
                self.assertNotIn("alns", artifacts)
                self.assertNotIn("alns", extra)
            alns_job = self.job | {"strategy": {"variant": "alns",
                                                "alns": alns.job_section({"variant": "alns"}, BODY, [])}}
            evolve_eval.evaluate_solver(alns_job, BODY)
        released = engine.compose(BODY)
        self.assertEqual(seen[:4], [released] * 4)
        self.assertEqual(seen[4:], [alns.develop(released)] * 2)
        summary = evolve_store.summary(self.tmp, self.job, status="done", phases=[])
        self.assertFalse(any("alns" in p for p in summary["programs"]))


# ------------------------------------------------------------------------------- the reference solver's contract


class FixtureContractTest(unittest.TestCase):
    """The ALNS contract exercised on the reference solver: in this process (fake clock, internal checks) and through
    the engine with the published fixture checker."""

    def test_infeasible_start_linked_requests_and_optional_constraints(self):
        module = load_body()
        data = json.loads(instance("tight_instance").read_text())
        parsed = module._parse(data)
        start = module._construct(parsed)
        self.assertGreater(start.infeasibility(parsed), 0)  # the construction is infeasible (route length)
        answer = solve_with_clock(module, data)
        stats = module.ALNS_STATS
        self.assertGreater(stats["start_infeasibility"], 0)
        self.assertGreater(stats["first_feasible_s"], 0)
        self.assertEqual(module._validate(parsed, answer["routes"]), [])
        self.assertEqual(checked(PDP, "tight_instance", answer)[0], OK)
        # linked decisions: every removal operator takes a pickup and its delivery together
        rng = random.Random(4)
        for name, removal in module.REMOVALS.items():
            state = module._State(parsed, answer["routes"])
            removed = removal(parsed, state, 3, rng)
            self.assertTrue(removed, name)
            stops = [s for r in state.routes for s in r]
            self.assertEqual(sorted(abs(s) for s in stops if s > 0), sorted(abs(s) for s in stops if s < 0), name)
            self.assertFalse({abs(s) for s in stops} & set(removed), name)
        # optional constraints apply only when present
        heavy, total = [], 0
        for row in sorted(data["requests"], key=lambda r: -r["load"]):
            heavy.append(row["id"])
            total += row["load"]
            if total > data["capacity"]:
                break
        self.assertGreater(total, data["capacity"])
        overloaded = [heavy + [-rid for rid in heavy]]  # every pickup first: linked, but above capacity
        free = module._parse({k: v for k, v in data.items() if k not in ("capacity", "max_length")})
        self.assertFalse(any("capacity" in m or "max_length" in m for m in module._validate(free, overloaded)))
        self.assertTrue(any("above capacity" in m for m in module._validate(parsed, overloaded)))
        for folder, name in ((PDP, "tiny_instance"), (PDP_MAX, "tiny_instance"), (PDP_MAX, "open_instance")):
            with self.subTest(instance=f"{folder.name}/{name}"):
                raw = json.loads(instance(name, folder).read_text())
                answer = solve_with_clock(load_body(), raw)
                self.assertEqual(checked(folder, name, answer)[0], OK)

    def test_empty_and_single_legal_neighbourhoods(self):
        module = load_body()
        empty = json.loads(instance("empty_instance").read_text())
        self.assertEqual(solve_with_clock(module, empty), {"routes": [[], []], "objective_value": 0.0})
        self.assertEqual(module.ALNS_STATS["moves"], 0)
        self.assertEqual(module.ALNS_STATS["first_feasible_s"] is not None, True)
        self.assertEqual(checked(PDP, "empty_instance", {"routes": [[], []], "objective_value": 0.0})[0], OK)
        single = json.loads(instance("single_instance").read_text())
        answer = solve_with_clock(module, single)
        self.assertEqual(answer["routes"], [[1, -1]])
        self.assertEqual(checked(PDP, "single_instance", answer)[0], OK)

    def test_fixed_seed_replay_under_a_controlled_clock(self):
        data = json.loads(instance("tight_instance").read_text())
        runs = []
        for seed in (3, 3, 4):
            module = load_body()
            answer = solve_with_clock(module, data, seed=seed)
            runs.append((answer, copy.deepcopy(module.ALNS_STATS)))
        self.assertEqual(runs[0], runs[1])  # the same seed and clock: the same answer and statistics
        self.assertGreater(runs[0][1]["moves"], 20)
        self.assertNotEqual(runs[0][1]["operators"], runs[2][1]["operators"])  # another seed, another trajectory
        clock_times = [runs[0][1]["first_feasible_s"], runs[0][1]["last_improvement_s"]]
        self.assertTrue(all(0 < t <= 1.0 for t in clock_times))  # read from the fake clock (deadline 1.0 s)

    def test_incremental_checks_equal_the_full_checks(self):
        module = load_body()
        rng = random.Random(11)
        for folder, name in ((PDP, "tight_instance"), (PDP_MAX, "tiny_instance"), (PDP, "large_instance")):
            data = module._parse(json.loads(instance(name, folder).read_text()))
            ids = sorted(data["requests"])
            state = module._State(data, [[]])
            for step in range(150):
                rid = rng.choice(ids)
                if rid in state.unassigned:
                    k = rng.randrange(len(state.routes))
                    route, loads = state.routes[k], module._loads(data, state.routes[k])
                    i = rng.randrange(len(route) + 1)
                    j = rng.randrange(i, min(len(route), i + module.INSERT_WINDOW) + 1)
                    delta = module._insert_delta(data, route, rid, i, j)
                    added = module._insert_added(data, route, loads, state.lengths[k], rid, i, j, delta)
                    old_amount = module._route_violation(data, route)[0]
                    state.insert(data, rid, k, i, j, delta)
                    new_amount = module._route_violation(data, state.routes[k])[0]
                    self.assertAlmostEqual(new_amount - old_amount, added, delta=1e-6)
                    if old_amount == 0:
                        self.assertEqual(module._insert_ok(data, route, loads, state.lengths[k] - delta, rid, i, j,
                                                           delta), new_amount == 0)
                else:
                    state.remove(data, rid)
                for k, route in enumerate(state.routes):
                    self.assertAlmostEqual(state.lengths[k], module._route_length(data, route), delta=1e-9)
                self.assertAlmostEqual(state.objective(data), module._objective(data, state.routes), delta=1e-9)

    def test_drifting_incremental_estimates_are_rejected(self):
        for bias in (0.5, -0.5):
            with self.subTest(bias=bias):
                module = load_body()
                exact = module._insert_delta
                module._insert_delta = lambda *a, _exact=exact, _bias=bias: _exact(*a) + _bias
                data = json.loads(instance("tight_instance").read_text())
                answer = solve_with_clock(module, data)
                self.assertGreater(module.ALNS_STATS["drift"], 0)
                parsed = module._parse(data)
                self.assertEqual(module._validate(parsed, answer["routes"]), [])
                self.assertEqual(answer["objective_value"], module._objective(parsed, answer["routes"]))
                self.assertEqual(checked(PDP, "tight_instance", answer)[0], OK)

    def test_a_broken_repair_an_exception_after_the_first_answer_and_minimize_and_maximize(self):
        broken = {
            "raising_repair": "def raising_repair(data, state, removed, rng, feasible_only, deadline):\n"
                              "    raise RuntimeError('broken repair')",
            "corrupt_repair": "def corrupt_repair(data, state, removed, rng, feasible_only, deadline):\n"
                              "    for rid in list(state.unassigned):\n"
                              "        state.routes[0][:0] = [-rid, rid]\n"
                              "        state.unassigned.remove(rid)",
        }
        sources = {name: with_tail(code + f"\n\n\nREPAIRS['{name}'] = {name}\nALNS_CONFIG['weights']['{name}'] = 1.0")
                   for name, code in broken.items()}
        sources["late_failure"] = with_tail("def accept(config, current, trial, best, progress, rng):\n"
                                            "    raise RuntimeError('fails after the first feasible answer')")
        for name, body in sources.items():
            self.assertEqual(alns.layout(body)["ok"], True, name)
        rows = {}
        for name, body in sources.items():
            rows[name] = run(alns.develop(engine.compose(body)), [case("tight_instance")], workers=1).results[0]
        for name in broken:
            with self.subTest(name):
                row = rows[name]
                self.assertEqual(row.status, OK, row.message)  # the checker accepts the kept answer
                stats = alns.diagnostics_of(row)
                self.assertGreater(stats["operators"][name]["attempted"], 0)
                self.assertEqual(stats["operators"][name]["improving"], 0)
                if name == "raising_repair":
                    self.assertGreater(stats["errors"], 0)
                else:
                    self.assertEqual(stats["operators"][name]["repaired"], 0)  # never a complete valid state
        late = rows["late_failure"]
        stats = alns.diagnostics_of(late)
        self.assertEqual(late.status, OK, late.message)
        self.assertEqual(stats["errors"], 1)
        self.assertAlmostEqual(late.objective, stats["first_objective"], delta=1e-6)  # the first validated answer
        self.assertLess(late.seconds, 0.9)  # returned at once, not at the deadline
        # minimize and maximize: the improvement after the first answer is direction-correct
        for folder in (PDP, PDP_MAX):
            with self.subTest(folder.name):
                p = pdp(folder.name)
                report = run(alns.develop(engine.compose(BODY)), [Case(c.name, c.path, 2, TRAIN) for c in p.public],
                             folder)
                self.assertTrue(report.all_ok(), report.summary())
                found = alns.collect(report.results, p.direction)
                for record in found["cases"].values():
                    self.assertGreaterEqual(record["improvement"], 0.0)
                    worse = (record["final_objective"] > record["first_objective"]) if p.direction == "minimize" \
                        else (record["final_objective"] < record["first_objective"])
                    self.assertFalse(worse, record)

    def test_a_search_that_runs_into_the_deadline_still_writes_its_answer_in_time(self):
        """Timeout near serialization: on the large case one move outlasts the search window; the repair stops at the
        deadline, the expensive operators are abandoned and the saved answer is validated, written and the process
        exits inside the limit (contract point 5)."""
        row = run(alns.develop(engine.compose(BODY)), [case("large_instance")], workers=1).results[0]
        self.assertEqual(row.status, OK, row.message)
        self.assertLessEqual(row.seconds, engine.time_budget(2) + engine.EXIT_ALLOWANCE_S)
        self.assertEqual(a2.late_gaps(Report([row])), [])
        stats = alns.diagnostics_of(row)
        self.assertTrue(stats["first_feasible_s"] < 0.5)
        self.assertLess(stats["moves"], 50)


# ------------------------------------------------------------------------------------------------ comparison


class ComparisonTest(unittest.TestCase):
    def test_adaptive_against_fixed_weights_under_equal_time_inputs_seeds_and_caps(self):
        p = pdp()
        cases = [Case(c.name, c.path, 2, TRAIN) for c in p.public]
        seen = []

        def spy(source, batch, **kw):
            seen.append((source, [c.name for c in batch], [c.time_limit for c in batch]))
            return engine.evaluate(source, batch, **kw)

        result = ablation.adaptive_vs_fixed(BODY, cases, slug=p.slug, python=algo_python(), checker=p.checker,
                                            direction=p.direction, seeds=[5], workers=2, evaluate=spy)
        self.assertEqual(result["baseline"], ablation.FIXED)
        self.assertEqual(result["seeds"], [None, 5])
        self.assertEqual(result["limits"], {"tiny_instance": 2, "tight_instance": 2})
        self.assertEqual(result["caps"]["memory_mb"], engine.MEMORY_MB)
        self.assertEqual(result["order"], [["adaptive", "fixed"], ["fixed", "adaptive"]])  # alternating
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(names == ["tiny_instance", "tight_instance"] and limits == [2, 2]
                            for _s, names, limits in seen))
        for source, _n, _l in seen:
            self.assertIn(alns.MARK, source)
            self.assertIn("ALNS_CONFIG.update({'adaptive': " + ("True" if "'adaptive': True" in source else "False"),
                          source)
        self.assertEqual(sum("seed=5)" in s for s, _n, _l in seen), 2)  # the same seed for both variants
        for name in ("adaptive", "fixed"):
            summary = result["summary"][name]
            self.assertEqual((summary["runs"], summary["feasibility_rate"]), (4, 1.0))
            self.assertEqual(summary["first_feasible_s"]["n"], 4)  # time to first feasible ...
            self.assertEqual(summary["improvement"]["n"], 4)  # ... apart from the improvement after it
            self.assertGreater(summary["operators"]["greedy_repair"]["attempted"], 0)
        paired = result["paired"]["adaptive"]
        self.assertEqual(paired["pairs"], 4)
        self.assertEqual(paired["first_feasible_delta_s"]["n"], 4)
        self.assertEqual(result["variants"]["fixed"]["overrides"], {"adaptive": False})
        self.assertIn("repay its overhead", result["question"])

    def test_the_paired_view_counts_feasibility_and_retries_unmeasured_rows(self):
        cases = [case("tiny_instance"), case("tight_instance")]
        calls = []

        def fake(source, batch, **kw):
            adaptive = "'adaptive': True" in source
            calls.append(("adaptive" if adaptive else "fixed", [c.name for c in batch]))
            rows = []
            for c in batch:
                slept = adaptive and c.name == "tiny_instance" and len(calls) == 1
                fails = not adaptive and c.name == "tight_instance"
                stats = {"first_feasible_s": 0.1 if adaptive else 0.3, "first_objective": 100.0, "moves": 5,
                         "operators": {"greedy_repair": {"attempted": 5, "accepted": 2, "repaired": 5, "improving": 1,
                                                         "seconds": 0.2}}}
                rows.append(RunResult(case=c.name, kind=c.kind, status=HOST_SLEPT if slept else
                                      INFEASIBLE if fails else OK, message="", objective=None if fails else
                                      (80.0 if adaptive else 90.0), claimed=None, seconds=1.0, limit=c.time_limit,
                                      log=f"{alns.MARK} {json.dumps(stats)}"))
            return Report(rows)

        result = ablation.adaptive_vs_fixed(BODY, cases, slug="toypdp", python="python", checker=None,
                                            direction="minimize", fixed_weights="equal", evaluate=fake)
        self.assertEqual(result["retried"], [{"round": 0, "cases": ["tiny_instance"], "attempt": 1}])
        self.assertEqual(result["incomplete"], [])
        paired = result["paired"]["adaptive"]
        self.assertEqual(paired["pairs"], 1)
        self.assertAlmostEqual(paired["mean_score"], 90.0 / 80.0)
        self.assertEqual(paired["feasible_only_here"], ["tight_instance#0"])
        self.assertEqual(paired["first_feasible_delta_s"]["mean"], -0.2)
        self.assertEqual(result["summary"]["fixed"]["feasibility_rate"], 0.5)
        self.assertEqual(result["variants"]["fixed"]["overrides"]["weights"],
                         {n: 1.0 for n in alns.layout(BODY)["operators"]})
        with self.assertRaises(ValueError):
            ablation.adaptive_vs_fixed(GREEDY, cases, slug="toypdp", python="python", checker=None,
                                       direction="minimize", evaluate=fake)
        with self.assertRaises(ValueError):
            ablation.compare({"a": {"body": BODY}}, cases, slug="toypdp", python="python", checker=None,
                             direction="minimize", baseline="b", evaluate=fake)

    def test_the_comparison_is_reusable_for_more_variants(self):
        """Plan task 13 adds variants with other bodies (the unchanged parent, relaxation, hybrid): compare() takes any
        number, each against the baseline; a body without ALNS_STATS reports its FORA_PROGRESS time instead."""
        cases = [case("tiny_instance")]

        def fake(source, batch, **kw):
            parent = "ALNS_CONFIG" not in source
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=100.0 if parent else 95.0,
                                     claimed=None, seconds=1.0, limit=c.time_limit, first_feasible_s=0.4,
                                     log="" if parent else f'{alns.MARK} {{"first_feasible_s": 0.2}}') for c in batch])

        variants = {"parent": {"body": GREEDY}, "fixed": {"body": BODY, "overrides": {"adaptive": False}},
                    "alns": {"body": BODY}}
        result = ablation.compare(variants, cases, slug="toypdp", python="python", checker=None, direction="minimize",
                                  baseline="parent", seeds=[1, 2], evaluate=fake)
        self.assertEqual(set(result["paired"]), {"fixed", "alns"})
        self.assertEqual(result["summary"]["parent"]["first_feasible_s"]["mean"], 0.4)
        self.assertEqual(result["summary"]["alns"]["first_feasible_s"]["mean"], 0.2)
        self.assertEqual(result["summary"]["parent"]["runs"], 3)  # every round runs every variant ...
        self.assertEqual({r["seed"] for r in result["rows"] if r["variant"] == "parent"}, {None})  # GREEDY: no seed
        self.assertEqual([r["seed"] for r in result["rows"] if r["variant"] == "alns"], [None, 1, 2])
        self.assertAlmostEqual(result["paired"]["alns"]["mean_score"], 100.0 / 95.0, places=5)


class DevelopmentReportTest(unittest.TestCase):
    def test_development_row(self):
        found = {"version": 1, "cases": {}, "summary": alns.summarize([alns.case_record(
            RunResult(case="c", kind=TRAIN, status=OK, message="", objective=8.0, claimed=8.0, seconds=1.0, limit=2),
            {"first_feasible_s": 0.1, "first_objective": 10.0, "last_improvement_s": 0.5, "moves": 9,
             "operators": {"op": {"attempted": 9, "accepted": 3, "repaired": 9, "improving": 2, "seconds": 0.4}}},
            "minimize")])}
        row = alns.development_row(Candidate(solver="x", origin="A3", metrics={"alns": found}))
        self.assertEqual(row["first_feasible_s"]["mean"], 0.1)
        self.assertEqual(row["improvement"]["mean"], 0.2)
        self.assertEqual(row["operators"]["op"]["improving"], 2)
        self.assertIsNone(alns.development_row(Candidate(solver="x", origin="A3")))

    def test_the_paired_development_table_shows_a3_diagnostics(self):
        from tests import test_paired as tp
        from tests.test_strategy_plan import SAFE, harness_plan
        from tests import test_coord_flow as flow
        from fora.agents import a1_formulation as a1

        body = mock.patch.object(tp, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = tp.Paired(self, sets=["strategy.alns=true"])
        h.seed_incumbent("inc")
        found = {"version": 1, "cases": {}, "summary": alns.summarize([])}

        def formulate(problem, ctx):
            ctx.ask("a1", [{"role": "user", "content": "formulate"}])
            f = flow.formulation(1)
            f.methods[0].strategy = harness_plan()
            return f

        def evolve(problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
                   start_level=None, **kw):
            out = h.evolve(problem, baseline, f, train, refs, ctx, out_dir=out_dir, iterations=iterations, top=top,
                           seed_offset=seed_offset, start_level=start_level)
            for cand in out:
                cand.metrics["alns"] = found  # what fora.evolve_eval records for an alns search
            return out

        with mock.patch.object(a1, "formulate", side_effect=formulate), \
                mock.patch.object(a3, "evolve", side_effect=evolve):
            h.run()
        rows = [v for track in tp.NAMES for line in h.state(track)["paired"]["lines"].values()
                for v in line.get("variants") or [] if v.get("variant") == "H" and not v.get("skipped")]
        self.assertTrue(rows)
        self.assertTrue(all(r["alns"] == alns.development_row(Candidate(solver="x", origin="A3", metrics={"alns": found}))
                            for r in rows), rows)


    def test_a_disabled_paired_table_has_no_alns_rows(self):
        from tests import test_paired as tp
        from tests.test_strategy_plan import SAFE

        body = mock.patch.object(tp, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = tp.Paired(self)
        h.seed_incumbent("inc")

        def evolve(*args, **kw):
            out = h.evolve(*args, **kw)
            for cand in out:
                cand.metrics["alns"] = {"version": 1, "cases": {}, "summary": alns.summarize([])}
            return out

        with mock.patch.object(a3, "evolve", side_effect=evolve):
            h.run()
        rows = [v for track in tp.NAMES for line in h.state(track)["paired"]["lines"].values()
                for v in line.get("variants") or []]
        self.assertTrue(any(v.get("variant") == "H" and not v.get("skipped") for v in rows))
        self.assertFalse(any("alns" in v or "strategy" in v for v in rows), rows)


# ------------------------------------------------------------------------------------- protocol and runtime


class ProtocolAndRuntimeTest(unittest.TestCase):
    def test_the_protocol_binds_the_alns_templates(self):
        entry = strategy.protocol_entry(make_ctx(overrides=ALNS).settings)
        for name in ("a2_alns", "a3_alns", "alns_development", "alns_layout"):
            self.assertEqual(len(entry["templates"][name]), 64)
        self.assertIn("alns", entry["disabled"])
        self.assertEqual(json.loads(json.dumps(entry)), entry)

    def test_worker_imports_under_python_312(self):
        python = ROOT / ".venv-evolve" / "bin" / "python"
        if not python.exists():
            self.skipTest("no .venv-evolve")
        script = ("from fora import types, engine, llm, safety, evolve_worker, strategy, alns, ablation, evolve_eval\n"
                  f"print(alns.layout(open({str(FIXTURE)!r}).read())['ok'])\n")
        done = subprocess.run([str(python), "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), "True", done.stderr)


# ------------------------------------------------------------------------------------- one real A3 search


class A3SearchTest(unittest.TestCase):
    """A real OpenEvolve worker (fake model replies) on the toy pickup-and-delivery fixture: the evaluator's diagnostics
    reach result.json and the model's artifacts."""

    def test_an_alns_search_records_diagnostics_for_every_evaluated_program(self):
        from tests.search_fixtures import SearchCase, diff

        class Search(SearchCase, unittest.TestCase):
            def runTest(self):
                pass

        harness = Search()
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        harness.script({"a3": [diff('    "reaction": 0.3,', '    "reaction": 0.5,', "React faster.")]})
        ctx = harness.ctx()
        ctx.settings.extra.setdefault("sections", {})["strategy"] = dict(ALNS["strategy"])
        p = pdp()
        cases = [Case(c.name, c.path, 2, TRAIN) for c in p.public]
        base = Candidate(solver=BODY, origin="A2", method="greedy-ratio", formulation_version=1)
        sel = strategy.select(base, [planned("alns")], strategy.settings(ALNS["strategy"]))
        self.assertEqual(sel["variant"], "alns")
        refs = run(engine.compose(BODY), cases).objectives()
        out = ctx.run_dir / "evolution"
        a3.evolve(p, base, legacy(), cases, refs, ctx, out_dir=out, iterations=1, strategy=sel)
        result = json.loads((out / "result.json").read_text())
        self.assertEqual(result["calls"], 1)
        self.assertGreaterEqual(len(result["programs"]), 2)  # the seed and the child
        for program in result["programs"]:
            self.assertEqual(set(program["alns"]["cases"]), {"tiny_instance", "tight_instance"}, program["metrics"])
            self.assertIn("first feasible at", program["artifacts"]["alns"])
        job = json.loads((out / "job.json").read_text())
        self.assertTrue(job["strategy"]["alns"]["diagnostics"])


if __name__ == "__main__":
    unittest.main()
