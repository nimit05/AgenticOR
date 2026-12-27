"""Combined search, baseline reserve and evidence ordering. All model responses are scripted."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import combined, evolve_eval, fallback, iterative, lessons, llm, plateau, portal_audit, registry, selection, transfer
from fora.agents import a3_evolution as a3
from fora.agents import a5_checker as a5
from fora.types import CHECKER_ERROR, REVISE, TIMEOUT, TRAIN, VALIDATION, Candidate, Report
from tests.search_fixtures import SearchCase, formulation, read, references, train_cases
from tests.support import toy_problem
from tests.test_select_units import case, row, scored
from tests.test_team import TeamRun


class WorkerTests(SearchCase, unittest.TestCase):
    def search(self, replies, *, recover=False):
        p, ctx = toy_problem(), self.ctx()
        ctx.settings.extra["sections"]["combined"]["enabled"] = True
        cases, code = train_cases(p), read("greedy.py")
        refs = references(p, code, cases, ctx)
        if recover:
            code = code.replace("return sorted(items, key=key)", 'raise ValueError("broken")')
        seed = Candidate(solver=code, origin="A2", method="greedy", formulation_version=1)
        self.script({"a3": replies})
        out = ctx.run_dir / "search"
        found = a3.evolve(p, seed, formulation(), cases, refs, ctx, out_dir=out, iterations=len(replies),
                          feasibility=recover)
        result = json.loads((out / "result.json").read_text())
        self.assertEqual(result["status"], "done", result.get("error"))
        self.assertEqual(result["calls"], ctx.budget.used["a3"])
        return found, result, [json.loads(line)["messages"][-1]["content"] for line in ctx.record.read_text().splitlines()]

    def test_rewrite_feedback_and_combination(self):
        code = read("greedy.py")
        better = code.replace('it["weight"]', '-it["value"] / it["weight"]', 1)
        changed = better.replace("def solve(", "def not_allowed(")
        out, result, prompts = self.search(["density\n```python\n" + changed + "\n```",
                                            code.replace('it["weight"]', 'it["weight"] + 1', 1), code])
        self.assertEqual(out[0].solver, better)
        self.assertEqual(result["calls"], 3)
        self.assertIn("structural", prompts[0])
        self.assertIn("density", prompts[1])
        self.assertIn("Combine", prompts[2])
        self.assertIn("Best algorithm blocks", prompts[2])
        self.assertIn("Duplicate", result["phases"][0]["attempts"][2]["rejection"])

    def test_ties_return_remaining_budget_for_harder_cases(self):
        replies = [read("greedy.py").replace("key = ", f"adjust = {i}\n    key = ") for i in range(5)]
        out, result, _ = self.search(replies)
        self.assertFalse(out)
        self.assertEqual(result["calls"], 3)
        facts = plateau.assess(result)
        self.assertTrue(facts["flat"])
        decision = plateau.decide(facts, left_s=500, window_s=600, calls_left=4, restarts=0, max_restarts=1,
                                  patience=6, iterations=5, harder_possible=True, harder_done=False)
        self.assertEqual(decision["action"], "harder")

    def test_recovery_scores_full_case_set(self):
        out, result, _ = self.search([read("greedy.py")] * 3, recover=True)
        self.assertEqual(out[0].metrics["train_quality"], 1)
        self.assertEqual(result["seed"]["metrics"]["feasible"], 0)
        self.assertEqual(result["calls"], 1)
        self.assertEqual(result["phases"][0]["stop"], "feasible draft")

    def test_cut_replies_and_cosmetic_edits_are_rejected(self):
        seed = read("greedy.py")
        with self.assertRaises(ValueError):
            iterative.rewrite(seed, llm.Reply(seed), 10000)
        self.assertEqual(iterative.fingerprint(seed), iterative.fingerprint("# new\n" + seed))

    def test_edits_apply_to_the_shown_program_and_stay_inside_its_blocks(self):
        seed = read("greedy.py")
        current = seed.replace('it["weight"]', 'it["weight"] + 1', 1)
        line = next(row for row in current.splitlines() if 'it["weight"] + 1' in row)

        def change(old, new):
            return f"tighter key\n<<<<<<< SEARCH\n{old}\n=======\n{new}\n>>>>>>> REPLACE\n"

        code, idea = iterative.propose(seed, current, change(line, line.replace("+ 1", "+ 2")), 10**5, True)
        self.assertEqual((code, idea), (current.replace("+ 1", "+ 2"), "tighter key"))
        marker = next(row for row in seed.splitlines() if "EVOLVE-BLOCK-END" in row)
        outside = seed.splitlines()[0]
        for old, new, why in (("not there", "x = 1", "occurs 0 times"), ("", "x = 1", "occurs 0 times"),
                              (marker, "x = 1", "inside the editable"), (outside, "import os", "inside the editable"),
                              (line, marker, "inside the editable")):
            with self.assertRaisesRegex(ValueError, why):
                iterative.propose(seed, current, change(old, new), 10**5, True)
        with self.assertRaises(ValueError):  # without the option an edit is not a reply
            iterative.propose(seed, current, change(line, line), 10**5, False)
        self.assertEqual(iterative.propose(seed, current, seed, 10**5, True)[0], seed)

    def test_a_clear_loss_stops_early_and_a_close_attempt_runs_on_every_case(self):
        ran = []

        def fake(source, cases, **kw):
            ran.append([c.name for c in cases])
            return Report([replace(row(c.name), objective=self.answers[c.name]) for c in cases])

        job = {"cases": [case(n, TRAIN).to_dict() for n in "abcd"], "references": dict.fromkeys("abcd", 100.0),
               "early": {"cases": 2, "drop": 0.015}, "rebase": True, "iterative": True, "direction": "maximize",
               "slug": "toy", "python": "", "checker": "x", "workers": 2, "seed_program": "",
               "screen": {"enabled": False}}
        with mock.patch.object(evolve_eval.engine, "evaluate", side_effect=fake):
            for value, runs in ((90.0, [["a", "b"]]), (99.0, [["a", "b"], ["c", "d"]])):
                ran.clear()
                self.answers = dict.fromkeys("abcd", value)
                metrics, _, extra = evolve_eval.evaluate_solver(job, read("greedy.py"))
                self.assertEqual(ran, runs)
                self.assertEqual(bool(metrics.get("screened_out")), value == 90)
                self.assertEqual(len(extra["report"]), 2 if value == 90 else 4)
            self.assertAlmostEqual(metrics["combined_score"], 0.99)
            self.assertEqual(metrics["failures"], 0)
            ran.clear()  # the seed has no references yet: it always runs on every case
            evolve_eval.evaluate_solver(job | {"references": {}}, read("greedy.py"))
            self.assertEqual(ran, [["a", "b", "c", "d"]])

    def test_exploration_panel_keeps_extremes(self):
        cases = [case(f"train-{i:02}", TRAIN) for i in range(18)] + [case("public")]
        panel = iterative.panel(cases)
        self.assertEqual(len(panel), 8)
        self.assertTrue({"train-00", "train-17", "public"} <= {c.name for c in panel})
        with self.assertRaises(ValueError):
            iterative.panel([scored("sealed")])

    def test_trials_use_one_clock_and_full_limits_are_untouched(self):
        cases = [case(f"c{i}", TRAIN, limit=60) for i in range(24)]
        trials = a3.trial_cases(cases, 1200, 4, 6)
        self.assertEqual({c.time_limit for c in trials}, {17})
        self.assertEqual({c.time_limit for c in cases}, {60})
        self.assertEqual(len(trials), 24)

    def test_unmeasured_recovery_cannot_pass(self):
        result = Report([row("a"), row("b", CHECKER_ERROR)])
        metrics, _, _ = evolve_eval.report_metrics(
            dict(iterative=True, feasibility=True, direction="maximize"), result, 2)
        self.assertEqual(metrics["unmeasured"], 1)
        self.assertEqual(metrics["combined_score"], 0)

    def test_independent_validation_distributions(self):
        ctx = self.ctx()
        ctx.settings.extra["sections"]["combined"]["enabled"] = True
        prompts = [a5.suite_construction(replace(ctx, run_dir=ctx.run_dir / folder), VALIDATION)
                   for folder in combined.VERIFIERS.values()]
        self.assertIn("natural joint distribution", prompts[0])
        self.assertIn("changes in the joint distribution", prompts[1])
        self.assertEqual(a5.suite_construction(ctx, VALIDATION), a5.CONSTRUCTIONS[VALIDATION])


class ReserveTests(unittest.TestCase):
    def test_stall_rotates_to_a_c2_approved_alternative(self):
        h = TeamRun(self)
        h.launch()
        h.phases()
        parents = [parent for action, _, parent in h.wrote if action == "evolve"]
        self.assertEqual(len(parents), 2)
        self.assertTrue(parents[0].endswith("-m1"))
        self.assertTrue(parents[1].endswith("-m2"))
        self.assertFalse(h.errors())

    def test_baseline_deadline_is_absolute_and_improve_recovers_time(self):
        h = TeamRun(self)
        h.launch()
        run = h.coordinator()
        run.st["phase"] = "baseline"
        run.dev_deadline()
        first = run.ctx.budget.deadline
        self.assertAlmostEqual(first, run.full - 0.45 * h.budget["tracks_window_s"], places=3)
        run.dev_deadline()
        self.assertEqual(run.ctx.budget.deadline, first)
        run.st["phase"] = "improve"
        run.dev_deadline()
        self.assertEqual(run.ctx.budget.deadline, run.full)

    def failed_draft(self):
        h = TeamRun(self)
        h.launch()
        run = h.coordinator()
        run.begin("baseline")
        run.prepare_inputs()
        method = run.reviewed.methods[0]
        base = run.build(method)
        side = run.drafts[base.id]["writer"]
        draft = replace(base, solver=base.solver + "\n# EVOLVE-BLOCK-START\n# EVOLVE-BLOCK-END\n")
        run.note_draft(draft, writer=side, calls=[], start=base)
        lessons.record(run.ctx.run_dir, dict(key_id=registry.key_id(run.key), stage="C1", candidate=draft.id,
                       sha256=run.base_sha(draft), method=method.name, decision=REVISE,
                       failures=[{"status": "infeasible"}], failed=1, cases=3))
        self.assertEqual(run.repair_seed()[0].id, draft.id)

        def evolve(*args, **kwargs):
            self.assertTrue(kwargs.pop("feasibility"))
            self.assertLessEqual(kwargs["iterations"], 6)
            return h.evolve(*args, **kwargs)

        run.save()
        return h, draft, side, evolve

    def test_recovery_restarts_with_both_reviews_and_ledger_coverage(self):
        h, _, _, evolve = self.failed_draft()
        run = h.coordinator()
        run.begin("improve")
        run.prepare_inputs()
        with mock.patch.object(a3, "evolve", side_effect=evolve):
            run.repair_search()
        self.assertEqual(run.st["recovery_search"]["result"], "verified")
        self.assertTrue(all(run.st["counters"][k] == 1 for k in ("C1", "C2")))
        self.assertTrue(run.covered(run.base_sha(run.candidate(run.st["incumbent"]))))

    def test_recovery_stays_private_and_starts_back_at_c1(self):
        h, draft, side, evolve = self.failed_draft()
        run = h.coordinator()
        run.begin("improve")
        run.prepare_inputs()
        with mock.patch.object(a3, "evolve", side_effect=evolve), mock.patch.object(run, "develop", return_value=False) as develop:
            run.repair_search()
            run.repair_search()
            develop.assert_called_once()
            child = develop.call_args.kwargs["start"]
            self.assertEqual(develop.call_args.kwargs["stage"], "C1")
            self.assertEqual(run.drafts[child.id]["writer"], side)
            self.assertEqual(run.drafts[child.id]["base"], run.drafts[draft.id]["base"])
            self.assertFalse(run.st.get("incumbent"))
            self.assertEqual(run.st["recovery_search"]["result"], "unverified")


class OrderingTests(unittest.TestCase):
    policy = selection.Policy(matched=True, min_ordinary=1, min_adversarial=0, worst_drop=0)

    def profiles(self, **values):
        cases = [scored("v1"), scored("v2")]
        self.plan = selection.plan(cases, self.policy)
        profiles = {}
        for name, vals in values.items():
            report = Report([row(c.name, objective=v, kind=VALIDATION) if v is not None
                             else row(c.name, TIMEOUT, kind=VALIDATION) for c, v in zip(cases, vals)])
            profiles[name] = selection.profile([report, report], cases, self.plan, "maximize", self.policy)
        transfer.attach(profiles, "maximize")
        return profiles

    def test_capped_witness_tie_broken_on_matched_objectives(self):
        profiles = self.profiles(a=[20, 10], b=[30, 10], c=[None, 10])
        self.assertEqual(profiles["b"]["Q"], profiles["a"]["Q"])
        self.assertEqual(profiles["c"]["matched_mean"], 0.5)
        decision = selection.decide(profiles, {"c": ["timeout"]}, policy=self.policy,
                                    incumbent=None, plan_=self.plan)
        self.assertEqual(decision["winner"], "b")
        self.assertEqual(selection._reduced(profiles["a"], {"v2"}, self.policy)["matched_mean"], 1)

    def test_capped_regression_cannot_replace_incumbent(self):
        profiles = self.profiles(a=[30, 10], b=[20, 14])
        verdict = selection.judge(profiles["b"], profiles["a"], self.policy)
        self.assertFalse(verdict["accept"])
        self.assertEqual(verdict["worst_case"], "v1")

    def test_incomplete_is_not_an_improvement(self):
        p = self.profiles(a=[10], b=[10, 10])
        self.assertIsNone(p["a"]["matched_mean"])
        self.assertEqual(transfer.signal(p, 0)["status"], "insufficient")

    def test_discrimination_report_never_identifies_a_case(self):
        p = self.profiles(a=[10, 10], b=[10, 10])
        self.assertEqual(transfer.signal(p, 0)["status"], "flat")
        p = self.profiles(a=[30, 10], b=[20, 10])
        signal = transfer.signal(p, 0)
        self.assertEqual((signal["ties"], signal["distinguishing_cases"]), (1, 1))
        self.assertNotIn("v1", json.dumps(signal))

    def test_minimization_and_fallback_prioritize_feasibility(self):
        p = self.profiles(a=[2, 2], b=[5, 5])
        transfer.attach(p, "minimize")
        self.assertEqual(p["a"]["matched_mean"], 1.0)
        self.assertEqual(p["b"]["matched_mean"], 0.4)
        first = dict(name="a", public_native=True, Q=1.3, matched_mean=1.0, blocking_count=1)
        other = first | dict(name="b", Q=1.4, matched_mean=0.4)
        self.assertEqual(fallback.rank([first, other])[0]["name"], "a")
        self.assertEqual(fallback.rank([first, other | dict(blocking_count=0)])[0]["name"], "b")

    def test_audit_cannot_mix_cohorts_or_promote_a_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "runs/p/r"
            (root / "benchmarks").mkdir()
            (run / "final").mkdir(parents=True)
            a, b, c = "a" * 64, "b" * 64, "c" * 64
            cohort = dict(key_id="k", cohort="test", records=[dict(sha256=a, score=0.7), dict(sha256=b, score=0.9)])
            (root / "benchmarks/portal.json").write_text(json.dumps({"p": cohort}))
            (run / "protocol.json").write_text(json.dumps({"problem": dict(slug="p", key_id="k")}))
            decision = dict(kind="fallback", winner=a, scores={a: dict(Q=1.2), b: dict(Q=1), c: dict(Q=2)})
            state = json.dumps({"decisions": [decision]})
            (run / "final/state.json").write_text(state)
            self.assertFalse(portal_audit.observations(root, "p", "different"))
            result = portal_audit.audit(run, root=root)
            self.assertTrue(result["ranking_disagreement"])
            self.assertEqual(result["best_observed_portal"][0]["sha256"], b)
            self.assertEqual(result["comparisons"][0]["agreements"]["Q"]["pairs"], 1)
            self.assertEqual((run / "final/state.json").read_text(), state)
            cohort["records"][0]["sha256"] = a[:8]
            (root / "benchmarks/portal.json").write_text(json.dumps({"p": cohort}))
            with self.assertRaises(ValueError):
                portal_audit.observations(root, "p", "k")
