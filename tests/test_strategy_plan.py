"""Plan task 10: A1's strategy plan reaches search (fora.strategy). Offline: fake model replies, toy knapsack.

    starter/.venv/bin/python -B -m unittest tests.test_strategy_plan -v
"""

import copy
import json
import subprocess
import unittest
from dataclasses import replace
from pathlib import Path

from fora import llm, strategy
from fora.agents import a1_formulation as a1
from fora.agents import a1_prompts
from fora.types import REVISE, Finding, Formulation, Review
from tests.support import ROOT, Script, as_json, make_ctx, toy_problem
from tests.test_a1a2_samples import FORMULATION, formulation_json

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
