"""Plan task 10: A1's strategy plan reaches search (fora.strategy). Offline: fake model replies, toy knapsack.

    starter/.venv/bin/python -B -m unittest tests.test_strategy_plan -v
"""

import copy
import json
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, llm, paired, safety, selection, strategy
from fora.agents import a1_formulation as a1
from fora.agents import a1_prompts
from fora.agents import a2_programmer as a2
from fora.agents import a2_prompts
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.types import OK, PASS, REVISE, TRAIN, Candidate, Case, Finding, Formulation, Kit, Report, Review, RunResult
from tests.support import ROOT, Script, algo_python, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import FORMULATION, GREEDY, MIP_SOLVER, a2_reply, formulation_json

ON = {"strategy": {"plan": True}}
ALNS = {"strategy": {"plan": True, "alns": True}}
ALL = {"strategy": {"plan": True, "alns": True, "relaxation": True, "hybrid": True}}


def considered(**fits) -> list[dict]:
    return [{"family": f, "fits": fits.get(f.replace("-", "_"), False),
             "why": f"{f}: {'fits the single capacity row' if fits.get(f.replace('-', '_')) else 'skipped for this run'}"}
            for f in strategy.FAMILIES]


def plan_json(selected: str = "local-search", **changes) -> dict:
    """A1's "strategy" object for the toy knapsack (R1 capacity constraint, R2 domain, R3 objective, R4 output)."""
    fits = {"constructive": True, "local_search": True, selected.replace("-", "_"): True}
    data = {
        "selected": selected, "families": list(dict.fromkeys([selected, "local-search", "constructive"])),
        "considered": considered(**fits),
        "requirements": ["R1", "R2", "R3", "R4"],
        "construction": "greedy by value density while R1 holds; every step feasible",
        "decisions": ["whether item i is chosen"],
        "moves": [{"name": "swap one chosen item for one unchosen item", "cost": "O(1) with the running load"}],
        "separable": ["R1"] if selected not in strategy.PRICED_FAMILIES else [],
        "coupling": [] if selected not in strategy.PRICED_FAMILIES else ["R1"],
        "recovery": "drop the least dense items until R1 holds again, then revalidate",
        "stopping": "the internal deadline or 200 swaps without a gain",
        "resources": "linear memory; a swap pass is O(n) at the largest size",
        "experiment": {"hypothesis": "swaps close the greedy gap", "baseline": "the unchanged greedy parent",
                       "measure": "development score above the parent", "abandon": "no gain on two seeds"},
    }
    data.update(changes)
    return data


def with_plans(**plans) -> dict:
    """FORMULATION with a "strategy" on the named methods (by name)."""
    data = copy.deepcopy(FORMULATION)
    for method in data["methods"]:
        if method["name"] in plans:
            method["strategy"] = plans[method["name"]]
    return data


class SettingsTest(unittest.TestCase):
    def test_defaults_are_off_and_the_section_is_validated(self):
        ctx = make_ctx()
        self.assertEqual(strategy.settings(ctx.settings), strategy.DEFAULTS)  # fora.toml [strategy]: all off
        self.assertFalse(strategy.enabled(ctx.settings))
        self.assertEqual(strategy.allowed(ctx.settings), strategy.CONTROL_FAMILIES)
        self.assertTrue(strategy.enabled({"alns": True}))  # an experiment implies plans
        self.assertEqual(strategy.allowed({"alns": True}), (*strategy.CONTROL_FAMILIES, "alns"))
        self.assertEqual(strategy.allowed(ALL["strategy"]), strategy.FAMILIES)
        for bad, fragment in (({"hybrid": True}, "needs alns and relaxation"), ({"plan": "yes"}, "true or false"),
                              ({"alsn": True}, "unknown key"), ({"repeats": 0}, "repeats")):
            with self.subTest(bad=bad):
                with self.assertRaises(strategy.StrategyError) as caught:
                    strategy.settings(bad)
                self.assertIn(fragment, str(caught.exception))
                self.assertFalse(strategy.enabled(bad))

    def test_freeze_records_only_an_enabled_run_and_keeps_its_first_settings(self):
        state: dict = {}
        self.assertEqual(strategy.freeze(state, {}), strategy.DEFAULTS)
        self.assertEqual(state, {})  # the control writes nothing
        values = strategy.freeze(state, ALNS["strategy"])
        self.assertTrue(values["alns"])
        self.assertEqual(state["strategy"]["settings"], values)
        self.assertEqual(strategy.freeze(state, {}), values)  # a later phase (or resume) with other settings


class PlanParseTest(unittest.TestCase):
    KINDS = {"R1": "constraint", "R2": "domain", "R3": "objective", "R4": "output"}

    def parse(self, data, allowed=strategy.CONTROL_FAMILIES):
        return strategy.parse_plan(data, method="greedy-ratio", requirements=self.KINDS, allowed_families=allowed)

    def assertRejected(self, fragment, data, allowed=strategy.CONTROL_FAMILIES):
        with self.assertRaises(ValueError) as caught:
            self.parse(data, allowed)
        self.assertIn(fragment, str(caught.exception))

    def test_a_complete_plan_is_normalized(self):
        plan = self.parse(plan_json())
        self.assertEqual(plan["version"], strategy.PLAN_VERSION)
        self.assertEqual(plan["selected"], "local-search")
        self.assertEqual([c["family"] for c in plan["considered"]], list(strategy.FAMILIES))
        self.assertEqual(plan["separable"], ["R1"])
        self.assertEqual(plan["experiment"]["abandon"], "no gain on two seeds")
        self.assertEqual(self.parse(plan), plan)  # a normalized plan parses to itself (kept on revision)
        self.assertTrue(strategy.valid(plan))
        self.assertEqual(len(strategy.plan_digest(plan)), 64)

    def test_rules(self):
        self.assertRejected("disabled in this run", plan_json("alns"))
        self.assertEqual(self.parse(plan_json("alns"), (*strategy.CONTROL_FAMILIES, "alns"))["selected"], "alns")
        self.assertRejected("must explain every family", plan_json(considered=considered(local_search=True)[:5]))
        self.assertRejected('"selected" must be one of', plan_json(families=["constructive"]))
        self.assertRejected("unknown families", plan_json(families=["local-search", "tabu"]))
        self.assertRejected("do not fit", plan_json(families=["local-search", "exact"]))
        self.assertRejected("unknown requirement ids", plan_json(requirements=["R1", "R9"]))
        self.assertRejected("kind 'constraint'", plan_json(coupling=["R3"]))
        self.assertRejected("both", plan_json(coupling=["R1"], separable=["R1"]))
        self.assertRejected("at least one move", plan_json(moves=[]))
        self.assertRejected("abandonment rule", plan_json(experiment={"hypothesis": "h", "baseline": "b",
                                                                      "measure": "m"}))
        self.assertRejected('"recovery"', plan_json(recovery=""))
        priced = (*strategy.CONTROL_FAMILIES, "decomposition")
        self.assertRejected("coupling constraint", plan_json("decomposition", coupling=[]), priced)
        self.assertEqual(self.parse(plan_json("decomposition"), priced)["coupling"], ["R1"])


class FormulationRoundTripTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def test_a_legacy_record_loads_with_empty_plans_and_serializes_unchanged(self):
        legacy = a1.parse_formulation(formulation_json(), version=1).to_dict()
        self.assertTrue(all("strategy" not in m for m in legacy["methods"]))
        loaded = Formulation.from_dict(json.loads(json.dumps(legacy)))
        self.assertEqual([m.strategy for m in loaded.methods], [{}, {}])
        self.assertEqual(json.dumps(loaded.to_dict()), json.dumps(legacy))  # byte for byte
        self.assertNotIn("strategy", repr(loaded.methods[0]))

    def test_a_new_plan_survives_serialization_and_resume(self):
        data = with_plans(**{"greedy-ratio": plan_json()})
        f = a1.parse_formulation(data, version=1, strategy=strategy.settings(ON["strategy"]))
        self.assertEqual(f.methods[0].name, "greedy-ratio")
        self.assertEqual(f.methods[0].strategy["selected"], "local-search")
        self.assertEqual(f.methods[1].strategy, {})  # optional beyond rank 1
        again = Formulation.from_dict(json.loads(json.dumps(f.to_dict())))
        self.assertEqual(again, f)
        self.assertEqual(again.to_dict()["methods"][0]["strategy"], f.methods[0].strategy)
        self.assertNotIn("strategy", again.to_dict()["methods"][1])

    def test_plans_are_ignored_when_every_switch_is_off_and_required_at_rank_1_when_on(self):
        data = with_plans(**{"greedy-ratio": plan_json()})
        self.assertEqual([m.strategy for m in a1.parse_formulation(data, version=1).methods], [{}, {}])
        with self.assertRaises(ValueError) as caught:
            a1.parse_formulation(with_plans(**{"mip-cuts": plan_json()}), version=1,
                                 strategy=strategy.settings(ON["strategy"]))
        self.assertIn('rank-1 method "greedy-ratio" has no "strategy"', str(caught.exception))

    def test_formulate_and_revise_carry_the_plan(self):
        reply = as_json(with_plans(**{"greedy-ratio": plan_json("alns")}))
        fake = Script({"a1": [reply]})
        ctx = make_ctx(fake, overrides=ALNS)
        f = a1.formulate(toy_problem(), ctx)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn("STRATEGY PLAN", prompt)
        self.assertIn("one of {constructive, exact, local-search, alns}", prompt)
        self.assertIn("instance time limits", prompt)
        self.assertEqual(f.methods[0].strategy["selected"], "alns")
        saved = json.loads((ctx.run_dir / "a1" / "formulation-v1.json").read_text())
        self.assertEqual(saved["methods"][0]["strategy"]["selected"], "alns")

        # A1 revision: the reply leaves "strategy" out of both methods; the rank-1 plan is kept by name
        revised_reply = formulation_json(responses=[{"finding": "F1", "action": "explained", "detail": "C1 enforces R1"}])
        fake = Script({"a1": [as_json(revised_reply)]})
        llm.set_responder(fake)
        review = Review("C0", REVISE, "formulation v1", findings=[Finding(observation="R1?", owner="A1")])
        v2 = a1.revise(toy_problem(), f, review, ctx)
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.methods[0].strategy, f.methods[0].strategy)
        prompt = fake.requests[0][1][-1]["content"]
        self.assertIn('"strategy"', prompt)  # the current plan is shown in the current formulation
        self.assertIn("keeps its current plan", prompt)

        # a revision that makes the kept plan inconsistent (R1 is no longer a constraint) is sent back
        broken = formulation_json(requirements=[
            {"id": "R1", "kind": "domain", "text": "total weight within capacity"},
            *FORMULATION["requirements"][1:]], constraints=[
            {"id": "C1", "name": "capacity", "expression": "sum_i w_i x_i <= W", "enforces": ["R1"]}])
        with self.assertRaises(ValueError) as caught:
            a1.parse_formulation(broken, version=3, previous=v2, strategy=strategy.settings(ALNS["strategy"]))
        self.assertIn("no longer fits", str(caught.exception))

    def test_a_legacy_formulation_revised_with_plans_on_gains_a_plan(self):
        old = Formulation.from_dict(a1.parse_formulation(formulation_json(), version=1).to_dict())
        reply = with_plans(**{"greedy-ratio": plan_json()}) | {
            "responses": [{"finding": "F1", "action": "changed", "detail": "added the plan"}]}
        fake = Script({"a1": [as_json(reply)]})
        ctx = make_ctx(fake, overrides=ON)
        review = Review("C0", REVISE, "formulation v1", findings=[Finding(observation="no plan", owner="A1")])
        v2 = a1.revise(toy_problem(), old, review, ctx)
        self.assertEqual(v2.methods[0].strategy["selected"], "local-search")
        self.assertNotIn('"strategy"', fake.requests[0][1][-1]["content"].split("## Independent review")[0])

    def test_the_control_prompt_is_unchanged(self):
        """Every [strategy] switch off: the formulate prompt is the one formulation_messages builds without the new
        arguments (byte for byte), and a volunteered plan is ignored."""
        reply = as_json(with_plans(**{"greedy-ratio": plan_json()}))
        fake = Script({"a1": [reply]})
        ctx = make_ctx(fake)
        problem = toy_problem()
        f = a1.formulate(problem, ctx)
        expected = a1_prompts.formulation_messages(problem, a1.public_stats(problem), a1.paper_hint(problem.slug), {},
                                                   "", "")
        self.assertEqual(fake.requests[0][1], expected)
        self.assertNotIn("STRATEGY", fake.requests[0][1][-1]["content"])
        self.assertTrue(all(not m.strategy for m in f.methods))
        self.assertNotIn("strategy", json.dumps(json.loads((ctx.run_dir / "a1" / "formulation-v1.json").read_text())))


RELAX = {"strategy": {"relaxation": True}}
SAFE = ("import time\n_START = time.monotonic()\n# EVOLVE-BLOCK-START\nK = 1\n# EVOLVE-BLOCK-END\n\n\n"
        "def solve(instance, time_limit_s):\n    return {'objective_value': 0.0 * K * _START, 'chosen': []}\n")


def planned(greedy: str = "local-search", mip: str | None = None, overrides=ALL) -> Formulation:
    """The toy formulation with a plan on greedy-ratio (rank 1) and optionally on mip-cuts."""
    plans = {"greedy-ratio": plan_json(greedy)} | ({"mip-cuts": plan_json(mip)} if mip else {})
    return a1.parse_formulation(with_plans(**plans), version=1, strategy=strategy.settings(overrides["strategy"]))


def legacy() -> Formulation:
    return a1.parse_formulation(formulation_json(), version=1)


def parent(code: str = GREEDY, method: str = "greedy-ratio", **kw) -> Candidate:
    return Candidate(solver=code, origin="A2", method=method, formulation_version=1, **kw)


def mip_parent() -> Candidate:
    return parent(MIP_SOLVER, "mip-cuts", uses_mip=True, exports_model=True)


def harness_plan(selected: str = "alns") -> dict:
    """A plan for tests.test_coord_flow.formulation(), whose only requirement is R1 (constraint)."""
    return strategy.parse_plan(plan_json(selected, requirements=["R1"]), method="m1", requirements={"R1": "constraint"},
                               allowed_families=strategy.FAMILIES)


class BoundariesTest(unittest.TestCase):
    def test_safe_and_unsafe_parents(self):
        self.assertTrue(strategy.boundaries(GREEDY)["safe"])  # a top-level block (non-MIP parent)
        self.assertTrue(strategy.boundaries(MIP_SOLVER)["safe"])  # a parameter block inside solve (exported MIP)
        cases = {
            "no EVOLVE-BLOCK": GREEDY.replace("# EVOLVE-BLOCK-START\n", "").replace("# EVOLVE-BLOCK-END\n", ""),
            "start clock": GREEDY.replace("_START = time.monotonic()", "_START = 0.0"),
            "solve() (input parsing": GREEDY.replace("def solve(", "# EVOLVE-BLOCK-START\ndef solve(") + "# EVOLVE-BLOCK-END\n",
            "returns inside": MIP_SOLVER.replace('    return {"objective_value"', '    # EVOLVE-BLOCK-START\n    return {"objective_value"')
            + "    # EVOLVE-BLOCK-END\n",
            "`_validate`": GREEDY.replace("# EVOLVE-BLOCK-END", "def _validate(s):\n    return True\n# EVOLVE-BLOCK-END"),
            "crosses": GREEDY.replace("    return sorted(", "# EVOLVE-BLOCK-END\n    return sorted(", 1)
            .replace("# EVOLVE-BLOCK-END\n\n\ndef solve", "\n\n\ndef solve"),
            "does not parse": "def solve(:\n",
        }
        for fragment, code in cases.items():
            with self.subTest(fragment):
                found = strategy.boundaries(code)
                self.assertFalse(found["safe"])
                self.assertTrue(any(fragment in p for p in found["problems"]), found)


class SelectionTest(unittest.TestCase):
    def test_method_primary_control_and_disabled_family(self):
        f, values = planned("alns", "exact"), strategy.settings(ALL["strategy"])
        sel = strategy.select(parent(), [f], values)
        self.assertEqual((sel["variant"], sel["method"]), ("alns", "greedy-ratio"))
        self.assertIn("method 'greedy-ratio'", sel["source"])
        self.assertEqual(sel["plan_sha256"], strategy.plan_digest(f.methods[0].strategy))
        self.assertEqual(sel["requirements"]["R1"], "[constraint] " + FORMULATION["requirements"][0]["text"])
        mip = strategy.select(mip_parent(), [f], values)  # an exported MIP parent gets its own method's plan
        self.assertEqual(mip["variant"], "exact")
        # a compatible pinned parent whose own (legacy) formulation has no plan: the track's primary plan
        pinned = strategy.select(parent(method="incumbent (migrated)"), [legacy(), f], values)
        self.assertEqual(pinned["variant"], "alns")
        self.assertIn("primary plan", pinned["source"])
        none = strategy.select(parent(), [legacy()], values)
        self.assertEqual((none["variant"], none["plan"]), (strategy.CONTROL, {}))
        unsafe = strategy.select(parent(GREEDY.replace("_START = time.monotonic()", "_START = 0.0")), [f], values)
        self.assertEqual(unsafe["variant"], strategy.CONTROL)
        self.assertIn("separately reviewed child", unsafe["why"])
        off = strategy.select(parent(), [f], strategy.settings(ON["strategy"]))  # alns disabled in this run
        self.assertEqual(off["variant"], strategy.CONTROL)
        self.assertIn("disables", off["why"])


class A2PlanTest(unittest.TestCase):
    def tearDown(self):
        llm.set_responder(None)

    def build(self, overrides, f):
        fake = Script({"a2": [a2_reply(GREEDY)]})
        ctx = make_ctx(fake, overrides=overrides)
        cand = a2.build(toy_problem(), f, f.methods[0], ctx)
        return fake.requests[0][1], cand, ctx

    def test_builds_and_repairs_get_the_plan_and_candidates_record_it(self):
        f = planned("alns")
        # plan task 11: GREEDY is no ALNS layout, so the alns build has layout gaps (fora.alns.gaps); with no repair
        # budget it is kept as the fallback without an a2:fix call (tests.test_alns covers the gap repair itself)
        messages, cand, ctx = self.build(ALL | {"budget": {"repairs": 0}}, f)
        prompt = messages[-1]["content"]
        self.assertIn("## Strategy plan for this method (A1; selected strategy: alns", prompt)
        self.assertIn("never import fora", prompt)
        self.assertLess(prompt.index("## Strategy plan for this method"), prompt.index("SOLVER CONTRACT"))
        self.assertLess(prompt.index("SOLVER CONTRACT"), prompt.index("Rules for this strategy"))
        record = cand.metrics["strategy"]
        self.assertEqual((record["variant"], record["method"]), ("alns", "greedy-ratio"))
        self.assertEqual(record["plan_sha256"], strategy.plan_digest(f.methods[0].strategy))
        saved = json.loads((ctx.run_dir / "a2" / f"candidate-{cand.id}.json").read_text())
        self.assertEqual(saved["metrics"]["strategy"]["variant"], "alns")
        fake = Script({"a2": [a2_reply(GREEDY.replace("max(it[\"weight\"], 1)", "max(it[\"weight\"], 2)"))]})
        llm.set_responder(fake)
        review = Review("C1", REVISE, cand.id, findings=[Finding(observation="slow", owner="A2")], feedback={"A2": "x"})
        repaired = a2.repair(toy_problem(), f, cand, review, ctx)
        self.assertIn("## Strategy plan for this method", fake.requests[0][1][-1]["content"])
        self.assertEqual(repaired.metrics["strategy"]["variant"], "alns")

    def test_the_control_prompt_ignores_a_plan(self):
        f = planned("local-search")
        with_plan, cand, _ = self.build({}, f)
        without, _, _ = self.build({}, legacy())
        self.assertEqual(with_plan, without)
        self.assertNotIn("strategy", cand.metrics)


class A3JobTest(unittest.TestCase):
    def setUp(self):
        self.problem = toy_problem()
        self.cases = [Case(c.name, c.path, 2, kind=TRAIN) for c in self.problem.public]
        self.ctx = make_ctx(overrides=ALL)

    def job(self, f, base, sel, **kw):
        return a3.build_job(self.problem, base, f, self.cases, {}, self.ctx, out_dir=self.ctx.run_dir / "evo",
                            iterations=4, top=2, max_calls=4, strategy=sel, **kw)

    def test_two_plans_distinguished_only_by_strategy_reach_different_jobs(self):
        base = parent()
        f1, f2 = planned("local-search"), planned("alns")
        self.assertEqual(f1.text(), f2.text())  # the formulation section cannot tell them apart
        s1, s2 = (strategy.select(base, [f], self.ctx.settings) for f in (f1, f2))
        j1, j2 = self.job(f1, base, s1), self.job(f2, base, s2)
        self.assertEqual({k for k in j1 if j1[k] != j2[k]}, {"phases", "strategy"})
        self.assertEqual((j1["strategy"]["variant"], j2["strategy"]["variant"]), ("local-search", "alns"))
        self.assertNotEqual(j1["strategy"]["configuration"]["plan_sha256"], j2["strategy"]["configuration"]["plan_sha256"])
        systems = {p["name"]: p["system"] for p in j2["phases"]}
        self.assertNotIn("# Strategy plan", systems["parameters"])
        for level in ("components", "strategy"):
            self.assertIn("# Strategy plan (A1's selected strategy for this parent, in full", systems[level])
            self.assertIn("Variant alns", systems[level])
        self.assertEqual(j2["strategy"]["configuration"]["phases"], ["components", "strategy"])
        self.assertEqual((j2["strategy"]["parent"], j2["strategy"]["seed"]), (base.id, j2["seed"]))
        # a restart from an evolved child records the actual parent and seed
        child = Candidate(solver=GREEDY.replace("max(it[\"weight\"], 1)", "max(it[\"weight\"], 3)"), origin="A3",
                          method=base.method, parent=base.id)
        again = self.job(f2, child, s2, seed_offset=1, start_level="components")
        self.assertEqual((again["strategy"]["parent"], again["strategy"]["line_parent"]), (child.id, base.id))
        self.assertEqual(again["strategy"]["seed"], again["seed"])
        self.assertNotEqual(again["seed"], j2["seed"])

    def test_evolved_candidates_record_variant_configuration_parent_and_seed(self):
        base, f = parent(), planned("alns")
        sel = strategy.select(base, [f], self.ctx.settings)
        job = self.job(f, base, sel)
        result = {"seed": {"metrics": {"combined_score": 1.0}}, "status": "done", "programs": [
            {"code": GREEDY.replace("max(it[\"weight\"], 1)", "max(it[\"weight\"], 4)"), "digest": "d1",
             "metrics": {"combined_score": 1.3}, "phase": "components"}]}
        picked = a3.select(result, base, 3, strategy=a3.strategy_record(job, sel))
        record = picked[0].metrics["strategy"]
        self.assertEqual(picked[0].method, base.method)  # inherited method name ...
        self.assertEqual((record["variant"], record["parent"], record["seed"], record["phase"]),
                         ("alns", base.id, job["seed"], "components"))  # ... but the actual search is recorded
        self.assertEqual(record["configuration"]["plan_sha256"], strategy.plan_digest(f.methods[0].strategy))
        self.assertEqual(record["plan"], f.methods[0].strategy)
        self.assertNotIn("strategy", a3.select(result, base, 3)[0].metrics)

    def test_an_unsafe_parent_stays_a_control_and_the_control_job_is_unchanged(self):
        f = planned("alns")
        unsafe = parent(GREEDY.replace("_START = time.monotonic()", "_START = 0.0"))
        sel = strategy.select(unsafe, [f], self.ctx.settings)
        job = self.job(f, unsafe, sel)
        self.assertEqual(job["strategy"]["variant"], strategy.CONTROL)
        self.assertEqual(job["strategy"]["configuration"]["phases"], [])
        self.assertFalse(any("# Strategy plan" in p["system"] for p in job["phases"]))
        control = self.job(f, parent(), None)
        self.assertEqual(control, self.job(legacy(), parent(), None))
        self.assertNotIn("strategy", control)


class A4PromptTest(unittest.TestCase):
    def setUp(self):
        self.problem = toy_problem()
        self.f = planned("local-search", "decomposition")
        self.sel = strategy.select(mip_parent(), [self.f], strategy.settings(ALL["strategy"]))

    def test_an_exported_mip_parent_gets_coupling_and_recovery_as_guidance(self):
        self.assertTrue(a4.applicable(mip_parent()))
        self.assertEqual(self.sel["variant"], "decomposition")
        section = strategy.a4_section(self.sel)
        prompt = a4._seed_prompt(self.problem, self.f, mip_parent(), "", section)
        self.assertIn("Coupling constraints: R1 [constraint]", prompt)
        self.assertIn("guidance only", prompt)
        seed = a4.Strengthening(code="", families=["cover"], arguments={"cover": "a valid argument"})
        self.assertIn("Coupling constraints: R1", a4.research_system(self.problem, self.f, mip_parent(), seed, "", section))
        self.assertEqual(a4._seed_prompt(self.problem, self.f, mip_parent(), "", strategy.a4_section(None)),
                         a4._seed_prompt(self.problem, self.f, mip_parent(), ""))
        ctx = make_ctx(overrides=ALL)
        cases = [Case(c.name, c.path, 2, kind=TRAIN) for c in self.problem.public]
        with mock.patch.object(a4, "seed_module", return_value=None) as seeded:
            a4.research(self.problem, self.f, mip_parent(), cases, {}, {}, ctx, out_dir=ctx.run_dir / "r", iterations=2,
                        strategy=self.sel)
            self.assertIs(seeded.call_args.kwargs["strategy"], self.sel)
            a4.research(self.problem, self.f, mip_parent(), cases, {}, {}, ctx, out_dir=ctx.run_dir / "r", iterations=2)
            self.assertNotIn("strategy", seeded.call_args.kwargs)  # the control's call, unchanged
            self.assertEqual(a4.research(self.problem, self.f, parent(), cases, {}, {}, ctx, out_dir=ctx.run_dir / "r",
                                         iterations=2, strategy=self.sel), [])  # a non-MIP parent: A4 not applicable
            self.assertEqual(seeded.call_count, 2)


class A5ReviewTest(unittest.TestCase):
    KIT = Kit(invariants=["I1: total weight within capacity"], verifier="", tiny=[], stress=[])

    def context(self, overrides, review) -> str:
        seen = []

        def critique(ctx, checkpoint, context, issues, **kw):
            seen.append(context)
            return None, "no model in this test"

        ctx = make_ctx(overrides=overrides)
        with mock.patch.object(a5, "_critique_or_none", side_effect=critique):
            review(ctx)
        return seen[0]

    def test_c0_sees_every_plan_and_c1_to_c4_the_candidate_plan(self):
        problem, f = toy_problem(), planned("alns", "exact")
        c0 = self.context(ALL, lambda ctx: a5.review_formulation(problem, self.KIT, f, ctx))
        self.assertIn("# Strategy plans (A1; part of the formulation under review)", c0)
        self.assertIn("## Method greedy-ratio (rank 1)", c0)
        self.assertIn("## Method mip-cuts (rank 2)", c0)
        cand = parent()
        c2 = self.context(ALL, lambda ctx: a5.review_baseline(problem, self.KIT, f, cand, Report([]), ctx))
        self.assertIn("# Strategy plan of the candidate (variant alns", c2)
        # an A3 child of a pinned parent: its plan comes from its search record, although the formulation has none
        sel = strategy.select(parent(method="old"), [legacy(), f], strategy.settings(ALL["strategy"]))
        job = {"strategy": strategy.job_record(sel, seed=7, phases=["components"])}
        child = Candidate(solver=GREEDY + "\n", origin="A3", method="old", parent=cand.id,
                          metrics={"strategy": a3.strategy_record(job, sel)})
        c3 = self.context(ALL, lambda ctx: a5.review_candidate(problem, self.KIT, cand, child, {}, ctx, checkpoint="C3",
                                                              formulation=legacy()))
        self.assertIn("# Strategy plan of the candidate (variant alns", c3)
        self.assertIn("A violation is a defect of the code's author", c3)

    def test_the_control_reviews_are_unchanged(self):
        problem = toy_problem()
        self.assertEqual(self.context({}, lambda ctx: a5.review_formulation(problem, self.KIT, planned(), ctx)),
                         self.context({}, lambda ctx: a5.review_formulation(problem, self.KIT, legacy(), ctx)))
        self.assertEqual(
            self.context({}, lambda ctx: a5.review_baseline(problem, self.KIT, planned(), parent(), Report([]), ctx)),
            self.context({}, lambda ctx: a5.review_baseline(problem, self.KIT, legacy(), parent(), Report([]), ctx)))


class CoordinatorTest(unittest.TestCase):
    """The standalone coordinator (tests.test_coord_flow.Harness) with safe solver bodies."""

    def harness(self, overrides=None):
        from tests import test_coord_flow as flow

        body = mock.patch.object(flow, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = flow.Harness(self, overrides=overrides)
        f = flow.formulation(1)
        f.methods[0].strategy = harness_plan()
        h.mock_formulate.side_effect = lambda problem, ctx: f
        calls = []

        def evolve(problem, baseline, formulation, train, refs, ctx, *, out_dir, iterations, top=3, **kw):
            calls.append(kw)
            return list(h.evolved)

        h.mock_evolve.side_effect = evolve
        return h, calls, f

    def test_the_selected_plan_reaches_a3_and_survives_a_resume_with_other_settings(self):
        h, calls, f = self.harness(ALL)
        self.assertEqual(coordinator.baseline_phase(h.problem, h.ctx)["status"], "released")
        saved = json.loads((h.ctx.run_dir / coordinator.FORMULATION).read_text())
        self.assertEqual(saved["methods"][0]["strategy"], f.methods[0].strategy)  # resume reads it back
        h.ctx.settings.extra["sections"]["strategy"] = {}  # every switch off for the next phase: the frozen ones win
        coordinator.improve_phase(h.problem, h.ctx)
        self.assertTrue(calls)
        sel = calls[0]["strategy"]
        self.assertEqual((sel["variant"], sel["plan_sha256"]), ("alns", strategy.plan_digest(f.methods[0].strategy)))
        self.assertIn("method 'm1'", sel["source"])
        state = coordinator.load_state(h.ctx.run_dir)
        self.assertTrue(state["strategy"]["settings"]["alns"])
        self.assertEqual(state["strategy"]["searches"][-1]["variant"], "alns")
        self.assertTrue(any(e.get("stage") == "strategy" for e in state["history"]))
        self.assertTrue(h.ctx.settings.extra["sections"]["strategy"]["alns"])


class DisabledModeTest(unittest.TestCase):
    """Every [strategy] switch off (the fora.toml default): no new argument, job field, record or protocol effect
    anywhere, even with plans present in the formulation. A1, A2 and A5 prompts: FormulationRoundTripTest,
    A2PlanTest and A5ReviewTest; A3/A4 jobs and prompts: A3JobTest and A4PromptTest."""

    def test_the_coordinator_passes_no_strategy_and_records_none(self):
        h, calls, _ = CoordinatorTest.harness(self)
        coordinator.baseline_phase(h.problem, h.ctx)
        coordinator.improve_phase(h.problem, h.ctx)
        self.assertTrue(calls)
        self.assertEqual(calls, [{}] * len(calls))  # a3.evolve is called exactly as before
        state = coordinator.load_state(h.ctx.run_dir)
        self.assertNotIn("strategy", state)
        self.assertFalse(any(e.get("stage") == "strategy" for e in state["history"]))
        self.assertFalse(strategy.enabled(h.ctx.settings))

    def test_the_protocol_entry_says_disabled(self):
        entry = strategy.protocol_entry(make_ctx().settings)
        self.assertFalse(entry["enabled"])
        self.assertEqual(entry["settings"], strategy.DEFAULTS)
        self.assertEqual(entry["families"]["allowed"], list(strategy.CONTROL_FAMILIES))
        self.assertIn("no development diagnostics", entry["disabled"]["alns"])  # plan task 11

    def test_no_alns_contract_reward_rules_or_diagnostics(self):
        """Plan task 11 with every switch off, even for a method whose plan selects alns and an ALNS-shaped parent:
        A2's prompt has no ALNS contract and its build no layout gap, the A3 job no rules or "alns" section, the
        evaluator runs exactly engine.compose(...) and the selected candidates carry no diagnostics."""
        from fora import alns, evolve_eval
        from tests.test_alns import BODY

        try:
            f = planned("alns")
            fake = Script({"a2": [a2_reply(GREEDY)]})
            ctx = make_ctx(fake)
            cand = a2.build(toy_problem(), f, f.methods[0], ctx)
            self.assertEqual([r[0] for r in fake.requests], ["a2:build"])  # no layout gap, so no a2:fix
            self.assertNotIn("ALNS", fake.requests[0][1][-1]["content"])
            self.assertFalse(any("ALNS" in g for g in cand.metrics["gaps"]))
        finally:
            llm.set_responder(None)
        problem = toy_problem()
        cases = [Case(c.name, c.path, 2, kind=TRAIN) for c in problem.public]
        base = parent(BODY)
        job = a3.build_job(problem, base, f, cases, {}, ctx, out_dir=ctx.run_dir / "evo", iterations=2, top=1,
                           max_calls=2)
        self.assertNotIn("strategy", job)
        self.assertFalse(alns.wanted(job))
        self.assertNotIn("Adaptive large neighbourhood", json.dumps(job))
        seen = []

        def fake_run(source, batch, **kw):
            seen.append(source)
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="", objective=1.0, claimed=1.0,
                                     seconds=0.1, limit=c.time_limit) for c in batch])

        job |= {"out": str(ctx.run_dir / "evo"), "screen": {"enabled": False}}
        with mock.patch.object(engine, "evaluate", side_effect=fake_run):
            metrics, artifacts, extra = evolve_eval.evaluate_solver(job, BODY)
        self.assertEqual(set(seen), {engine.compose(BODY)})
        self.assertNotIn("alns", artifacts)
        self.assertNotIn("alns", extra)
        result = {"seed": {"metrics": {"combined_score": 1.0}}, "status": "done", "programs": [
            {"code": BODY.replace('"reaction": 0.3', '"reaction": 0.5'), "digest": "d", "phase": "parameters",
             "metrics": {"combined_score": 1.5}, "alns": {"cases": {}, "summary": {}}}]}
        self.assertNotIn("alns", a3.select(result, base, 1)[0].metrics)

    def test_no_decomposition_path_even_with_a_decomposition_plan(self):
        """Plan task 12: with every switch off a formulation whose plan selects decomposition changes nothing: no A4
        proposal call, no "a4_paths" or "proposals" in the search record, no R variant, and A3 gets A4's share as
        before. The relaxation templates are still bound by the protocol (their digests, like every template's)."""
        h, calls, f = CoordinatorTest.harness(self)
        f.methods[0].strategy = harness_plan("decomposition")
        with mock.patch.object(a4, "propose_decomposition", side_effect=AssertionError("never called")) as propose:
            coordinator.baseline_phase(h.problem, h.ctx)
            coordinator.improve_phase(h.problem, h.ctx)
        self.assertFalse(propose.called)
        self.assertEqual(calls, [{}] * len(calls))
        comparison = json.loads((h.ctx.run_dir / "comparison.json").read_text())
        self.assertNotIn("R", {r["variant"] for r in comparison["rows"]})
        self.assertNotIn("strategy", coordinator.load_state(h.ctx.run_dir))
        templates = strategy.protocol_entry(make_ctx().settings)["templates"]
        self.assertTrue({"relaxation_a4_proposal", "relaxation_a2_integration", "relaxation_a5_review"} <= set(templates))


    def test_no_hybrid_variant_ablation_or_planned_ablation_even_with_a_hybrid_plan(self):
        """Plan task 13 with every switch off: a formulation whose plan selects hybrid, ALNS-layout parents, and still
        no A4 proposal, no HR, no ablation, no ablation in the launch plan, no frozen record on any nominee, A3 called
        exactly as before; the hybrid templates are still bound by the protocol (their digests, like every template's)."""
        from tests.test_hybrid import PairedHybridRunTest

        test = PairedHybridRunTest("test_with_the_hybrid_switch_off_there_is_no_hr_and_no_ablation")
        self.addCleanup(test.doCleanups)  # the harness's patches and folders go with this test
        with mock.patch.object(a4, "propose_decomposition", side_effect=AssertionError("never called")) as propose:
            h, _record, seen = test.run_paired(sets=[], selected="hybrid")
        self.assertFalse(propose.called)
        self.assertEqual((seen["combine"], seen["integrate"]), ([], []))
        work = json.loads((h.run_dir / "budget.json").read_text())["work"]
        self.assertFalse(any("ablation" in row for row in work["lines"].values()))
        self.assertNotIn("no-ablation", [t["level"] for t in work["levels"]])
        from tests import test_paired as tp

        for track in tp.NAMES:
            state = h.state(track)
            self.assertNotIn("strategy", state)
            for line in state["paired"]["lines"].values():
                self.assertNotIn("ablation", line)
                self.assertNotIn("strategy", line)
                self.assertFalse({"R", "HR"} & {v["variant"] for v in line.get("variants") or []})
                self.assertNotIn("ablation", line.get("nominee") or {})
            self.assertFalse(list((h.run_dir / track).rglob("ablation.json")))
        entry = strategy.protocol_entry(make_ctx().settings)
        self.assertIn("no development ablation", entry["disabled"]["hybrid"])
        self.assertTrue({"hybrid_a2_integration", "hybrid_a5_candidate"} <= set(entry["templates"]))
        self.assertTrue(seen["evolve"])
        self.assertEqual(seen["evolve"], [{}] * len(seen["evolve"]))  # a3.evolve is called exactly as before


class ProtocolTest(unittest.TestCase):
    def test_the_entry_is_a_plain_dict_of_settings_budgets_templates_seeds_and_disabled_mode(self):
        entry = strategy.protocol_entry(make_ctx(overrides=ALL).settings)
        self.assertEqual(json.loads(json.dumps(entry)), entry)
        self.assertTrue(entry["enabled"])
        self.assertEqual(entry["settings"], strategy.DEFAULTS | ALL["strategy"])
        self.assertEqual(entry["families"]["allowed"], list(strategy.FAMILIES))
        self.assertEqual(set(entry["templates"]), set(strategy.TEMPLATES) | {"families"})
        self.assertTrue(all(len(v) == 64 for v in entry["templates"].values()))
        self.assertEqual(entry["seeds"]["variant_seeds"], [1, 2, 3])
        self.assertEqual((entry["budgets"]["new_roles"], entry["budgets"]["extra_calls"]), ([], 0))
        self.assertIn("control", entry["disabled"])
        broken = strategy.protocol_entry({"hybrid": True})  # recorded, never raised (the run start refuses it)
        self.assertFalse(broken["enabled"])
        self.assertIn("needs alns and relaxation", broken["invalid"])

    def test_resolved_protocol_binds_the_entry(self):
        problem = toy_problem()
        off, on = make_ctx().settings, make_ctx(overrides=ALNS).settings
        code = config.code_revision()
        a, b = (paired.resolved_protocol(s, problem, code=code) for s in (off, on))
        self.assertEqual(a["strategy"], strategy.protocol_entry(off))
        self.assertEqual(b["strategy"], strategy.protocol_entry(on))
        self.assertNotEqual(config.protocol_digest(a), config.protocol_digest(b))
        paths = {d["path"] for d in config.protocol_differences(a, b)}
        self.assertIn("strategy.settings.alns", paths)
        # plan task 8 (protocol version 3) also binds the whole configuration, so [strategy] differs there too
        self.assertTrue(all(p.startswith(("strategy.", "configuration.strategy.")) for p in paths), paths)

    def test_a_strategy_edit_after_launch_cannot_change_finalize(self):
        """Plan task 8 (protocol version 3): finalize runs under the configuration frozen at launch (config.FROZEN),
        so a [strategy] edit after launch is reported as a difference and the frozen settings are restored: the edit
        never takes effect and nothing is left unrestorable."""
        problem, launch = toy_problem(), make_ctx(overrides=ALNS).settings
        saved = paired.resolved_protocol(launch, problem)
        saved["digest"] = config.protocol_digest(saved)
        _, same = paired.apply_protocol(saved, {"strategy": {"plan": True, "alns": True}}, problem, None)
        self.assertFalse(same["held"], same)
        merged, edited = paired.apply_protocol(saved, {}, problem, None)  # every switch back off at finalize
        self.assertIn("strategy.settings.alns", {d["path"] for d in edited["differences"]})
        self.assertEqual((edited["applied"], edited["unrestorable"], edited["held"]), ("saved protocol", [], False))
        self.assertTrue(merged[config.FROZEN]["strategy"]["alns"])  # the launch's switches, not the edited ones


class PairedStrategyTest(unittest.TestCase):
    """A paired run (tests.test_paired.Paired) with [strategy] alns: both tracks, both starting points (the pinned
    incumbent copy, whose own formulation predates plans, and the fresh build), every phase a new process."""

    def test_both_lines_of_both_tracks_follow_the_plan_and_finalize_authenticates_it(self):
        from tests import test_coord_flow as flow
        from tests import test_paired as tp

        body = mock.patch.object(tp, "BODY", SAFE)
        body.start()
        self.addCleanup(body.stop)
        h = tp.Paired(self, sets=["strategy.alns=true"])
        h.seed_incumbent("inc")
        plan = harness_plan()
        calls = []

        def formulate(problem, ctx):
            ctx.ask("a1", [{"role": "user", "content": "formulate"}])
            f = flow.formulation(1)
            f.methods[0].strategy = dict(plan)
            return f

        def evolve(problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
                   start_level=None, **kw):
            calls.append((ctx.run_dir.name, Path(out_dir).name, kw.get("strategy")))
            return h.evolve(problem, baseline, f, train, refs, ctx, out_dir=out_dir, iterations=iterations, top=top,
                            seed_offset=seed_offset, start_level=start_level)

        with mock.patch.object(a1, "formulate", side_effect=formulate), \
                mock.patch.object(a3, "evolve", side_effect=evolve):
            record = h.run()
        protocol = json.loads((h.run_dir / "protocol.json").read_text())
        self.assertEqual(protocol["strategy"], strategy.protocol_entry(h.base))
        self.assertTrue(protocol["strategy"]["settings"]["alns"])
        self.assertFalse(record["protocol"]["held"], record["protocol"])
        lines = set()
        for track in tp.NAMES:
            state = h.state(track)
            self.assertTrue(state["strategy"]["settings"]["alns"])
            for row in state["strategy"]["searches"]:
                lines.add((track, row["line"]))
                self.assertEqual((row["variant"], row["plan_sha256"]), ("alns", strategy.plan_digest(plan)), row)
                self.assertIn("method 'm1'", row["source"])
                if row["line"] == "incumbent":  # the pinned copy's own formulation predates plans: the track's plan
                    self.assertIn("the track's reviewed formulation", row["source"])
            for tag, line in state["paired"]["lines"].items():
                if line.get("strategy"):
                    self.assertEqual(line["strategy"]["variant"], "alns")
                    measured = [v for v in line.get("variants") or [] if not v.get("skipped") and v.get("candidate")]
                    self.assertTrue(all("strategy" in v for v in measured), measured)
        self.assertEqual(lines, {(t, line) for t in tp.NAMES for line in ("incumbent", "fresh")})
        self.assertTrue(calls)
        self.assertTrue(all(sel is not None and sel["variant"] == "alns" for _run, _out, sel in calls), calls)


STRATEGY_SOLVER = '''import time
_START = time.monotonic()

import random


# EVOLVE-BLOCK-START
REMOVE = 2


def _destroy(chosen, items, rng):
    keep = list(chosen)
    for _ in range(min(REMOVE, len(keep))):
        keep.pop(rng.randrange(len(keep)))
    return keep


def _repair(keep, items, capacity, rng):
    out, load = list(keep), sum(items[i]["weight"] for i in keep)
    rest = [i for i in items if i not in set(keep)]
    rng.shuffle(rest)
    for i in rest:
        if load + items[i]["weight"] <= capacity:
            out.append(i)
            load += items[i]["weight"]
    return out
# EVOLVE-BLOCK-END


def _valid(chosen, items, capacity):
    return len(set(chosen)) == len(chosen) and all(i in items for i in chosen) and \\
        sum(items[i]["weight"] for i in chosen) <= capacity


def _objective(chosen, items):
    return sum(items[i]["value"] for i in chosen)


def solve(instance, time_limit_s, seed=0):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    items = {it["id"]: it for it in instance["items"]}
    capacity = instance["capacity"]
    rng = random.Random(seed)
    best = ()
    for step in range(200):
        if time.monotonic() > deadline:
            break
        try:
            trial = _repair(_destroy(best, items, rng), items, capacity, rng)
        except Exception:
            continue
        if _valid(trial, items, capacity) and _objective(trial, items) > _objective(best, items):
            best = tuple(trial)
    return {"objective_value": _objective(best, items), "chosen": list(best)}
'''


class AlgorithmRuntimeTest(unittest.TestCase):
    def test_a_strategy_solver_is_standalone_seeded_and_keeps_its_boundaries(self):
        safety.check(STRATEGY_SOLVER)
        self.assertTrue(strategy.boundaries(STRATEGY_SOLVER)["safe"])
        self.assertTrue(selection.takes_seed(STRATEGY_SOLVER))  # the existing optional seed convention
        for dependency in ("import fora.strategy\\n", "import alns\\n"):  # no runtime dependency on fora or a package
            with self.assertRaises(safety.Unsafe):
                safety.check(dependency + STRATEGY_SOLVER)
        problem = toy_problem()
        released, rerun = engine.compose(STRATEGY_SOLVER), engine.compose(STRATEGY_SOLVER, seed=5)
        self.assertNotIn("seed=", released.split("def _fora_main")[1])
        self.assertIn("seed=5)", rerun)
        for source in (released, rerun):
            report = engine.evaluate(source, list(problem.public), slug=problem.slug, python=algo_python(),
                                     checker=problem.checker)
            self.assertTrue(report.all_ok(), report.summary())


class Python312Test(unittest.TestCase):
    def test_strategy_imports_under_the_evolve_interpreter(self):
        python = ROOT / ".venv-evolve" / "bin" / "python"
        if not python.exists():
            self.skipTest("no .venv-evolve")
        script = ("from fora import types, engine, llm, safety, evolve_worker, strategy\n"
                  "print(strategy.boundaries('import time\\n_START = time.monotonic()\\n# EVOLVE-BLOCK-START\\n"
                  "K = 1\\n# EVOLVE-BLOCK-END\\ndef solve(i, t):\\n    return {}\\n')['safe'])\n")
        done = subprocess.run([str(python), "-B", "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.stdout.strip(), "True", done.stderr)


if __name__ == "__main__":
    unittest.main()
