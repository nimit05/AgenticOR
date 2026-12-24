"""A combined run with every advanced strategy on (fora.preflight.profile), offline: A1's plan selects the hybrid, A3
evolves an ALNS body, A4 proposes a decomposition, A2 integrates it (R) and prices the evolved body (HR), the ablation
runs with the prices off, and the one final comparison, C5 and C5A decide. On tests/test_team.py's TeamRun."""

import json
import unittest
from unittest import mock

from fora import ablation, changes, combined, engine, hybrid, preflight, registry, relaxation
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.types import HOLD, PASS, Candidate, Review
from tests import test_paired
from tests.test_alns import KNAPSACK_ALNS
from tests.test_hybrid import KNAPSACK_PRICED, pricing_log
from tests.test_paired import ASTRA, OPUS, tag_of, tagged
from tests.test_strategy_plan import harness_plan
from tests.test_team import TeamRun

PROPOSAL = {"sense": "maximize", "retained": [], "claims": [], "argument": "",
            "coupling": [{"requirement": "R1", "orientation": "<=", "expression": "sum_i w_i x_i <= C",
                          "multiplier": "nonnegative"}],
            "feasible_set": "every item chosen or not",
            "subproblems": [{"name": "item i", "decomposes_by": "item", "accuracy": "exact", "pool": "full",
                             "method": "choose when the priced value is positive"}],
            "recovery": {"algorithm": ["repair"], "keeps_best": True,
                         "description": "drop the least dense items until R1 holds"},
            "steps": {"initial": "zero price on the capacity", "rule": "lambda <- max(0, lambda + t g)",
                      "bounded": "t = 1/(1+k) / max(1, |g|)", "gap_based": False},
            "stop": ["time", "numeric"]}
VALUES = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "relax-": 12.0, "hr-": 13.0}
UNPRICED = 11.0  # what the hybrid reaches with its prices off


class StrategyRun(TeamRun):
    """TeamRun whose bodies follow the ALNS layout and whose mathematics is a decomposition."""

    def __init__(self, test, *, sets=()):
        super().__init__(test, sets=[*preflight.profile(600), "combined.search_phases=1", *sets])
        self.values = dict(VALUES)
        self.unpriced, self.judged = UNPRICED, PASS
        for target, name, value in (
                (test_paired, "BODY", KNAPSACK_ALNS), (a1, "formulate", self.formulate), (a3, "evolve", self.evolve),
                (a4, "propose_decomposition", self.propose), (a5, "review_decomposition", self.judge),
                (a2, "integrate_decomposition", self.relax), (a2, "integrate_hybrid", self.combine),
                (engine, "evaluate", self.evaluate)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            test.addCleanup(patcher.stop)

    def formulate(self, problem, ctx):
        found = super().formulate(problem, ctx)
        found.methods[0].strategy = harness_plan("hybrid")
        return found

    def evolve(self, *args, strategy=None, **kw):
        self.strategy = strategy
        return super().evolve(*args, **kw)

    def propose(self, problem, formulation, baseline, ctx, *, strategy, out_dir, attempts=2):
        ctx.ask("a4:decomposition", [{"role": "user", "content": "propose"}])
        self.wrote.append(("propose", self.side(ctx), tag_of(baseline.solver)))
        proposal = relaxation.parse_proposal(PROPOSAL, direction="maximize", requirements={"R1": "constraint"},
                                             coupling=["R1"])
        return a4.proposal_record(proposal, parent=baseline, selection=strategy, program=None,
                                  author={"role": "a4", "models": ctx.settings.models("a4")})

    def judge(self, problem, kit, formulation, record, found, ctx):
        ctx.ask("a5:decomposition", [{"role": "user", "content": "review"}])
        return Review("C4", self.judged, f"decomposition {record['sha256'][:12]}", evidence={
            "verdict": {"guidance": "acceptable", "verdict": "none", "covered": True, "gaps": [], "assumptions": []},
            "claims": "none"})

    def priced(self, ctx, role: str, parent, record, code: str, **metrics) -> Candidate:
        ctx.ask(f"a2:{role}", [{"role": "user", "content": role}])
        self.wrote.append((role, self.side(ctx), tag_of(parent.solver)))
        bound = {k: record.get(k) for k in ("sha256", "version", "proof", "review")} | {"claims": [], "removed": []}
        return Candidate(solver=code, origin="A2+A4", method=parent.method, parent=parent.id,
                         metrics={"decomposition": bound, **metrics})

    def relax(self, problem, formulation, parent, record, ctx, gate=()):
        return self.priced(ctx, "decomposition", parent, record, tagged(f"relax-{tag_of(parent.solver)}"))

    def combine(self, problem, formulation, base, record, ctx, gate=()):
        code = f"# TAG:hr-{tag_of(base.solver)}\n" + KNAPSACK_PRICED
        return self.priced(ctx, "hybrid", base, record, code, hybrid=hybrid.record(base, record, code),
                           strategy={"variant": "hybrid", "plan": harness_plan("hybrid")})

    def evaluate(self, source, cases, **kw):
        report = super().evaluate(source, cases, **kw)
        if tag_of(source).startswith("hr-"):
            priced = "ALNS_CONFIG.update" not in source  # the ablation's switch
            for row in report.results:
                row.log = pricing_log(priced, "drop")
                if not priced and row.ok:
                    row.objective = row.claimed = self.unpriced
        return report

    @property
    def line(self) -> dict:
        return next(line for tag, line in self.st["paired"]["lines"].items() if tag.startswith("search-1-"))

    @property
    def variants(self) -> dict:
        return {v["variant"]: v for v in self.line["variants"]}


class StrategyTests(unittest.TestCase):
    def test_the_hybrid_of_both_models_is_built_ablated_reviewed_and_released(self):
        h = StrategyRun(self)
        record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.strategy["variant"], "hybrid")  # A3 follows A1's plan
        # B by GPT, H by Opus, and the mathematics, R and HR by GPT; HR starts from the evolved body
        self.assertEqual(sorted(w for w in h.wrote), sorted([
            ("build", "gpt", "m1"), ("evolve", "opus", "gpt-m1"), ("propose", "gpt", "gpt-m1"),
            ("decomposition", "gpt", "gpt-m1"), ("hybrid", "gpt", "gpt-m1-h(opus)")]))
        self.assertEqual({n: h.variants[n]["score"] for n in ("B", "H", "R", "HR")},
                         {"B": 1.0, "H": 1.1, "R": 1.2, "HR": 1.3})
        study = h.line["ablation"]
        self.assertTrue(study["ran"] and study["reserved"], study)
        self.assertEqual(study["variants"][ablation.PRICE_OFF], hybrid.NAME)
        self.assertEqual(study["contributions"]["combination"]["verdict"], "helps")
        best = h.nominees["hr-gpt-m1-h(opus)"]
        self.assertEqual((best["variant"], best["review_status"]), (hybrid.NAME, changes.STATUS_CROSS))
        self.assertEqual(best["ablation"]["sha256"], study["sha256"])
        chain = h.ledger().coverage(best["sha256"])
        self.assertEqual(([c.writer for c in chain.chain], chain.problems), (["gpt", "opus", "gpt"], ()))
        rows = map(json.loads, (h.run_dir / combined.TEAM / "calls.jsonl").read_text().splitlines())
        proposal, = (row["call"] for row in rows if row["role"] == "a4:decomposition")
        self.assertIn(proposal, chain.chain[-1].call_ids)  # HR contains A4's work
        # one comparison, then C5 and both models' C5A on exactly these bytes
        self.assertEqual(record["held"], [])
        self.assertEqual(record["decision"]["sha256"], best["sha256"], record["decision"])
        self.assertEqual(h.view()["incumbent"], best["sha256"])
        self.assertEqual({m for role, m, _ in h.model.asked if role == a5.APPROVAL_ROLE}, {OPUS, ASTRA})
        self.assertFalse(list((h.run_dir / "final").rglob("ablation.json")))

    def test_a_hybrid_whose_prices_bring_nothing_leaves_its_components(self):
        h = StrategyRun(self)
        h.unpriced = VALUES["hr-"]
        record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertTrue(h.variants["HR"]["blockers"])
        self.assertEqual(h.line["nominee"]["variant"], "R")
        self.assertEqual(record["decision"]["sha256"], h.line["nominee"]["sha256"], record["decision"])

    def test_the_next_phase_builds_on_an_accepted_decomposition_only(self):
        h = StrategyRun(self, sets=["combined.search_phases=2"])
        h.launch()
        h.phases()
        self.assertEqual(h.errors(), [])
        second = next(line for tag, line in h.st["paired"]["lines"].items() if tag.startswith("search-2-"))
        base = next(v for v in second["variants"] if v["variant"] == "B")
        self.assertEqual((base["score"], base["blockers"]), (1.0, []))  # the first phase's HR, its prices accepted
        parent = h.nominees["hr-gpt-m1-h(opus)"]["id"]
        self.assertEqual(base["candidate"], parent)
        run = h.coordinator()
        other = run.solution(parent)
        self.assertEqual(run.decomposition_blockers(other, None), [])  # approved when it was accepted
        other.solver = tagged("unreviewed")
        self.assertTrue(run.decomposition_blockers(other, None))

    def test_a_rejected_decomposition_leaves_the_unpriced_search(self):
        h = StrategyRun(self)
        h.judged = HOLD
        record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w for w in h.wrote if w[0] in ("decomposition", "hybrid")], [])
        self.assertEqual(h.line["nominee"]["variant"], "H")
        self.assertEqual(record["decision"]["sha256"], h.line["nominee"]["sha256"], record["decision"])

    def test_a_hybrid_whose_pricing_fails_a_case_never_leaves_the_team(self):
        h = StrategyRun(self)
        h.blocked = {"hr-": {h.problem.public[0].name}}
        record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertTrue(h.variants["HR"]["blockers"])
        self.assertNotIn("hr-gpt-m1-h(opus)", h.nominees)
        self.assertEqual(record["decision"]["sha256"], h.nominees["relax-gpt-m1"]["sha256"], record["decision"])


if __name__ == "__main__":
    unittest.main()
