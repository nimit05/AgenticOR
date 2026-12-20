"""Coordinator flows of the selection and release work: progressive head-to-head, reliability rejections,
release contests across runs, post-release rollback, plateau decisions. Agents and engine mocked (the
harness of test_coord_flow). Owner: five-select.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_select*.py' -v
"""

import json
import unittest
from pathlib import Path
from unittest import mock

from fora import coordinator, release
from fora.types import OK, PUBLIC, Candidate, Report, RunResult
from tests.support import make_ctx
from tests.test_coord_flow import Harness, RealEngineTest, tagged


def result_json(flat: bool) -> dict:
    scores = [1.0, 1.0, 1.0] if flat else [1.03, 1.0, 0.6]
    return {"status": "done", "seed": {"metrics": {"combined_score": 1.0, "time_share": 0.01}},
            "programs": [{"metrics": {"combined_score": s, "feasible": 1.0}} for s in scores],
            "phases": [{"name": "parameters", "stop": "plateau", "children": 6, "seconds": 60},
                       {"name": "components", "stop": "plateau", "children": 6, "seconds": 60}],
            "evaluated": 3, "calls": 12}


class SelectFlowBase(unittest.TestCase):
    overrides: dict | None = None

    def setUp(self):
        self.h = Harness(self, overrides=self.overrides)
        state = coordinator.baseline_phase(self.h.problem, self.h.ctx)
        self.assertEqual(state["status"], "released")
        self.base_id = state["incumbent"]["id"]
        self.base_source = self.h.released_source()
        self.h.order.clear()
        self.h.evaluations.clear()

    def cand(self, tag: str) -> Candidate:
        return Candidate(solver=tagged(tag), origin="A3", method="m1", parent=self.base_id)

    def comparison(self) -> dict:
        return json.loads((self.h.ctx.run_dir / "comparison.json").read_text())

    def ledger(self) -> dict:
        return release.load(self.h.ctx.settings, "toyknap")


class ProgressiveTests(SelectFlowBase):
    overrides = {"selection": {"screen_cases": 1, "finalists": 1}}

    def test_screen_then_full_head_to_head_promotes_the_best(self):
        h = self.h
        h.evolved = [self.cand("H1"), self.cand("H2"), self.cand("H3")]
        values = {"H1": 9.0, "H2": 12.0, "H3": 11.0}
        h.outcome = lambda tag, c: (OK, values.get(tag, 10.0))
        state = coordinator.improve_phase(h.problem, h.ctx)
        comparison = self.comparison()
        rows = {r["variant"]: r for r in comparison["rows"]}
        self.assertEqual(comparison["screen_cases"], [{"name": "tiny_instance", "limit": 5}])
        self.assertEqual(rows["H"]["stage"], "screen")  # H1 lost at the screen
        self.assertIn("screened out", rows["H"]["screen"]["why"])
        self.assertEqual(rows["H3"]["stage"], "screen")  # passed, but only one finalist goes on
        self.assertIn("took the full evaluation", rows["H3"]["screen"]["why"])
        self.assertEqual(rows["H2"]["stage"], "full")
        self.assertEqual(rows["H2"]["runs"], 2)  # the full run plus one rerun of the variability subset
        # H1 and H3 never ran beyond the one screen case
        self.assertTrue(all(len(cases) == 1 for tag, cases in h.evaluations if tag in ("H1", "H3")))
        self.assertEqual(state["incumbent"]["origin"], "A3")
        self.assertIn("# TAG:H2", h.released_source())
        decisions = {d["variant"]: d for d in comparison["decisions"]}
        self.assertEqual(decisions["H2"]["decision"], "promoted")
        self.assertIn("gain", decisions["H2"]["why"])
        rejected = [e for e in state["history"] if e["stage"] == "select" and e["event"] == "rejected"]
        self.assertEqual({e["variant"] for e in rejected}, {"H", "H3"})

    def test_every_eligible_challenger_gets_a_recorded_decision(self):
        h = self.h
        h.ctx.settings.extra["sections"]["selection"] |= {"screen_cases": 1, "finalists": 2}
        h.evolved = [self.cand("H1"), self.cand("H2")]
        values = {"H1": 11.0, "H2": 12.0}
        h.outcome = lambda tag, c: (OK, values.get(tag, 10.0))
        coordinator.improve_phase(h.problem, h.ctx)
        decisions = {d["variant"]: d for d in self.comparison()["decisions"]}
        self.assertEqual(decisions["H2"]["decision"], "promoted")
        self.assertEqual(decisions["H"]["decision"], "not chosen")
        self.assertIn("ranked below H2", decisions["H"]["why"])
        # the ledger keeps both verified versions; the promotion won the head-to-head of this comparison
        ledger = self.ledger()
        self.assertEqual([v["status"] for v in ledger["versions"]], ["superseded", "current"])
        self.assertEqual(ledger["versions"][1]["head_to_head"]["decision"], "won")
        self.assertTrue(any(r.startswith("reviews/C3-") for r in ledger["versions"][1]["reviews"]))
        self.assertTrue(release.verify(h.ctx.settings, "toyknap")["ok"])


class ReliabilityTests(SelectFlowBase):
    def run_with(self, outcome, evaluate=None) -> dict:
        h = self.h
        h.evolved = [self.cand("H1")]
        h.outcome = outcome
        if evaluate:
            h.mock_evaluate.side_effect = evaluate
        state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertEqual(self.h.released_source(), self.base_source)
        return self.comparison()["decisions"][0]

    def test_a_gain_inside_the_run_to_run_noise_is_not_reproducible(self):
        h = self.h
        real = h.evaluate

        def noisy(source, cases, **kw):  # the incumbent varies between its runs on the preselected difficult case
            report = real(source, cases, **kw)
            keep = kw.get("keep")
            if "# TAG:m1b1" in source and keep is not None and "repeat" in keep.name:
                for row in report.results:
                    if row.case == "validation-0":
                        row.objective = 11.0
            return report

        # H1 beats the incumbent's mean on validation-0 (1.07 vs 1.05) but not its best run (1.10): noise 0.05
        decision = self.run_with(lambda tag, c: (OK, 10.7 if tag == "H1" and c.name == "validation-0" else 10.0),
                                 evaluate=noisy)
        self.assertIn("no reproducible gain", decision["why"])
        self.assertIn("run-to-run noise", decision["why"])

    def test_a_large_drop_on_one_case_is_a_worst_case_regression(self):
        decision = self.run_with(lambda tag, c: (OK, (8.5 if c.name == "validation-0" else 12.0) if tag == "H1"
                                                 else 10.0))
        self.assertIn("worst-case regression on validation-0", decision["why"])
        history = [e for e in self.h.state()["history"] if e["event"] == "rejected"]
        self.assertIn("worst-case regression", history[0]["why"])


class ReleaseTests(SelectFlowBase):
    def second_run(self, name: str):
        # the baseline phase keeps one ordinary validation case (A6's adversarial twins come with the improve phase)
        ctx = make_ctx(None, tmp=self.h.tmp / "runs" / "toyknap" / name,
                       overrides={"selection": {"min_ordinary": 1, "min_adversarial": 0}})
        ctx.settings.root = self.h.tmp
        ctx.memory = mock.MagicMock()
        return ctx

    def test_a_new_run_must_beat_the_published_version_head_to_head(self):
        h = self.h
        ctx2 = self.second_run("r2")  # a rebuild from scratch: same quality as the published version
        state2 = coordinator.baseline_phase(h.problem, ctx2)
        self.assertEqual(state2["status"], "verified")
        self.assertEqual(h.released_source(), self.base_source)  # the previous verified version stays
        ledger = self.ledger()
        self.assertEqual([(v["version"], v["status"]) for v in ledger["versions"]], [("v1", "current"), ("v2", "kept_out")])
        self.assertEqual(ledger["versions"][1]["head_to_head"]["decision"], "lost")
        self.assertIn("no reproducible gain", ledger["versions"][1]["head_to_head"]["why"])
        self.assertTrue(any(e["event"] == "head-to-head" for e in state2["history"]))
        h2h = json.loads((release.folder(ctx2.settings, "toyknap") / "v2" / "evidence" / "head_to_head.json").read_text())
        self.assertEqual(h2h["against"], "v1")
        self.assertEqual(h2h["repeats"], 1)
        # a better rebuild wins its head-to-head and is published
        h.outcome = lambda tag, c: (OK, 12.0) if tag.startswith("m1b3") else (OK, 10.0)
        state3 = coordinator.baseline_phase(h.problem, self.second_run("r3"))
        self.assertEqual(state3["status"], "released")
        self.assertIn("# TAG:m1b3", h.released_source())
        ledger = self.ledger()
        self.assertEqual([v["status"] for v in ledger["versions"]], ["superseded", "kept_out", "current"])
        self.assertEqual(ledger["versions"][2]["head_to_head"]["decision"], "won")

    def test_post_release_check_failure_rolls_back(self):
        h = self.h
        real = h.evaluate
        public = [c.name for c in h.problem.public]

        def evaluate(source, cases, **kw):  # the submitted file of H1 fails when replayed after publishing
            if kw.get("keep") is None and [c.name for c in cases] == public and "# TAG:H1" in source:
                return Report([RunResult(case=c.name, kind=PUBLIC, status="crash", message="ImportError",
                                         objective=None, claimed=None, seconds=0.1, limit=c.time_limit) for c in cases])
            return real(source, cases, **kw)

        h.mock_evaluate.side_effect = evaluate
        h.evolved = [self.cand("H1")]
        h.outcome = lambda tag, c: (OK, 12.0 if tag == "H1" else 10.0)
        state = coordinator.improve_phase(h.problem, h.ctx)
        ledger = self.ledger()
        self.assertEqual([v["status"] for v in ledger["versions"]], ["current", "rolled_back"])
        self.assertEqual(ledger["events"][-1]["action"], "rollback")
        self.assertIn("post-release check failed", ledger["versions"][1]["rolled_back"]["why"])
        self.assertEqual(h.released_source(), self.base_source)
        self.assertEqual(state["incumbent"]["id"], self.base_id)
        self.assertTrue(any(e["event"] == "rolled back" for e in state["history"]))
        self.assertTrue(any(e["event"] == "reverted" for e in state["history"]))
        self.assertFalse(state["releases"][-1]["passed"])


class PlateauFlowTests(SelectFlowBase):
    def scripted(self, flat: list[bool]):
        calls = []

        def evolve(problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
                   start_level=None):
            calls.append({"parent": baseline.id, "iterations": iterations, "offset": seed_offset,
                          "level": start_level, "train": [c.name for c in train]})
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / "result.json").write_text(json.dumps(result_json(flat[min(len(calls), len(flat)) - 1])))
            return [] if flat[min(len(calls), len(flat)) - 1] else [self.cand(f"H{len(calls)}")]

        self.h.mock_evolve.side_effect = evolve
        return calls

    def test_a_search_with_signal_restarts_with_a_new_seed_then_stops(self):
        calls = self.scripted([False])
        state = coordinator.improve_phase(self.h.problem, self.h.ctx)
        actions = [d["action"] for d in state["search_decisions"]]
        self.assertEqual(actions, ["restart", "restart", "stop"])
        self.assertEqual([c["offset"] for c in calls], [0, 1, 2])
        self.assertEqual(calls[1]["level"], "strategy")  # the level the first search never reached
        self.assertEqual(calls[1]["parent"], self.cand("H1").id)  # from the best program so far
        self.assertIn("2 restart(s) made", state["search_decisions"][-1]["why"])
        rows = {r["variant"] for r in self.comparison()["rows"] if r.get("candidate")}
        self.assertTrue({"H", "H2", "H3"} <= rows)
        self.assertTrue(any(e["event"] == "plateau decision: restart" for e in state["history"]))

    def test_a_flat_search_restarts_on_harder_cases_then_gives_its_time_to_selection(self):
        calls = self.scripted([True])
        folder = self.h.ctx.run_dir / "cases" / "train"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "generator.py").write_text(RealEngineTest.GENERATOR)
        self.h.evolved = []
        state = coordinator.improve_phase(self.h.problem, self.h.ctx)
        self.assertEqual([d["action"] for d in state["search_decisions"]], ["harder", "stop"])
        self.assertIn("do not discriminate", state["search_decisions"][0]["why"])
        self.assertTrue(any(n.startswith("train-hard1") for n in calls[1]["train"]))
        self.assertFalse(any(n.startswith("train-hard1") for n in calls[0]["train"]))
        self.assertIn("train_hard1", state["datasets"])
        self.assertTrue(state["search_decisions"][-1]["spare"])
        self.assertTrue(any(k.startswith("train-hard1") for k in state["references"]))


if __name__ == "__main__":
    unittest.main()
