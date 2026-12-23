"""Selection, release ledger, plateau decisions, host sleep, progressive evaluation and the run pipeline.
Offline: no model, no Docker. Owner: five-select.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_select*.py' -v
"""

import itertools
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fora import config, engine, evolve_eval, plateau, release, run, selection
from fora.types import ADV_VALIDATION, CHECKER_ERROR, HOST_SLEPT, OK, PUBLIC, STRESS, TIMEOUT, VALIDATION, Case, Report, RunResult
from tests.support import algo_python, toy_problem

GREEDY = (
    "def solve(instance, time_limit_s):\n"
    "    items = sorted(instance['items'], key=lambda it: -it['value'] / max(it['weight'], 1))\n"
    "    room, chosen, value = instance['capacity'], [], 0\n"
    "    for it in items:\n"
    "        if it['weight'] <= room:\n"
    "            room -= it['weight']\n"
    "            chosen.append(it['id'])\n"
    "            value += it['value']\n"
    "    return {'objective_value': float(value), 'chosen': chosen}\n"
)
EMPTY = "def solve(instance, time_limit_s):\n    return {'objective_value': 0.0, 'chosen': []}\n"


def row(case, status=OK, objective=10.0, kind=PUBLIC, seconds=1.0, limit=10, **kw) -> RunResult:
    return RunResult(case=case, kind=kind, status=status, message="feasible" if status == OK else status,
                     objective=objective if status == OK else None, claimed=objective, seconds=seconds,
                     limit=limit, **kw)


def case(name, kind=PUBLIC, limit=10, path="", expected=None) -> Case:
    return Case(name, path, limit, kind, expected=expected)


def scored(name, kind=VALIDATION, reference=10.0, limit=10, path=""):
    """A validation case with a checker-verified witness objective (its fixed reference)."""
    return Case(name, path, limit, kind, expected={"feasible": True, "witness_objective": reference})


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.policy = selection.Policy(min_ordinary=1, min_adversarial=0)

    def test_case_groups_and_weights(self):
        self.assertEqual(selection.group(case("v", VALIDATION)), selection.ORDINARY)
        self.assertEqual(selection.group(case("a", ADV_VALIDATION)), selection.ADVERSARIAL)
        self.assertEqual(selection.case_class(case("adv-validation-k0-1", VALIDATION)), "ordinary")  # kind decides
        for kind in (PUBLIC, "tiny", "train", "regression", STRESS):
            self.assertEqual(self.policy.weight(case("x", kind)), 0.0)
        self.assertEqual((self.policy.weight(case("v", VALIDATION)), self.policy.weight(case("a", ADV_VALIDATION))),
                         (0.70, 0.30))
        cases = [case("p"), scored("v"), scored("a", ADV_VALIDATION)]
        plan = selection.plan(cases, selection.Policy(min_ordinary=1, min_adversarial=1))
        prof = selection.profile([Report([row("p", objective=12.0), row("v", objective=11.0, kind=VALIDATION),
                                          row("a", objective=5.0, kind=ADV_VALIDATION)])],
                                 cases, plan, "maximize", self.policy)
        self.assertAlmostEqual(prof["Q"], 0.7 * 1.1 + 0.3 * 0.5, places=6)  # the public 1.2 counts for nothing
        self.assertEqual((prof["V"], prof["A"], prof["worst"]), (1.1, 0.5, 0.5))

    def test_configured_weights_from_fora_toml_section(self):
        settings = config.load(overrides={"selection": {"weights": {"adversarial": 0.4}, "repeats": 3}})
        policy = selection.Policy.from_settings(settings)
        self.assertEqual(policy.weights, {"ordinary": 0.7, "adversarial": 0.4})
        self.assertEqual(policy.repeats, 3)
        self.assertEqual(policy.record()["min_gain"], 2e-4)
        with self.assertRaises(ValueError):  # the old per-kind weights are refused, never silently applied
            selection.Policy.from_settings(config.load(overrides={"selection": {"weights": {"public": 1.0}}}))

    def test_plan_fixes_references_and_holds_on_insufficient_cases(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for name, size in (("v1", 10), ("v2", 500), ("a1", 50)):
            (tmp / f"{name}.json").write_text("x" * size)
        cases = [scored("v1", path=str(tmp / "v1.json")), scored("v2", path=str(tmp / "v2.json")),
                 scored("a1", ADV_VALIDATION, path=str(tmp / "a1.json")),
                 case("v3", VALIDATION), case("v4", VALIDATION, expected={"feasible": None, "witness_objective": 3.0})]
        plan = selection.plan(cases, selection.Policy(min_ordinary=2, min_adversarial=1))
        self.assertIsNone(plan["hold"])
        self.assertEqual(plan["references"], {"v1": 10.0, "v2": 10.0, "a1": 10.0})
        self.assertEqual(plan["excluded"], {"v3": "missing reference", "v4": "unverified witness"})
        self.assertEqual(plan["difficult"], {"ordinary": "v2", "adversarial": "a1"})  # the largest per group
        self.assertEqual([c.name for c in plan["repeat"]], ["v2", "a1"])
        held = selection.plan(cases, selection.Policy())  # pilot defaults: 3 ordinary and 2 adversarial
        self.assertIn("insufficient independent cases: 2 ordinary", held["hold"])
        self.assertIn("1 adversarial", held["hold"])

    def test_gates_feasibility_first_and_sealed_names_hidden(self):
        cases = [case("p"), case("s1", STRESS, expected={"feasible": True}), case("v", VALIDATION),
                 case("u", VALIDATION)]
        runs = [Report([row("p", "crash"), row("s1", "infeasible", kind=STRESS), row("v", TIMEOUT, kind=VALIDATION),
                        row("u", "crash", kind=VALIDATION)])]
        blockers = selection.gates(runs, cases, known_feasible={"v"}, sealed={"s1"}, policy=self.policy)
        text = "; ".join(blockers)
        self.assertIn("failed public cases ['p']", text)
        self.assertIn("failed known-feasible cases ['v']", text)
        self.assertIn("failed 1 sealed known-feasible case(s)", text)
        self.assertNotIn("s1", text)
        self.assertNotIn("'u'", text)  # feasibility unknown and unsolved by the anchor: never a blocker

    def test_flaky_repeats_and_runtime_margin_block(self):
        cases = [case("p")]
        runs = [Report([row("p", seconds=9.8)]), Report([row("p", "crash")])]
        text = "; ".join(selection.gates(runs, cases, known_feasible=set(), sealed=set(), policy=self.policy))
        self.assertIn("inconsistent across repeated runs", text)
        self.assertIn("runtime margin 2.0% of the limit", text)

    def test_judge_requires_both_gains_above_the_noise(self):
        cases = [scored("v"), scored("w")]
        plan = selection.plan(cases, self.policy)

        def prof(*reports):
            return selection.profile(list(reports), cases, plan, "maximize", self.policy)

        v = lambda name, value: row(name, objective=value, kind=VALIDATION)  # noqa: E731
        noisy = prof(Report([v("v", 10.0), v("w", 10.0)]), Report([v("v", 10.8)]))  # range 0.08 on v: noise 0.04
        better = prof(Report([v("v", 10.5), v("w", 10.5)]), Report([v("v", 10.5)]))
        verdict = selection.judge(better | {"blockers": []}, noisy, self.policy)
        self.assertFalse(verdict["accept"])  # ordinary gain 0.03 (V 1.05 vs 1.02) inside the noise 0.04
        self.assertIn("run-to-run noise", verdict["why"])
        self.assertEqual(verdict["noise"]["V"], 0.04)
        steady = prof(Report([v("v", 10.0), v("w", 10.0)]), Report([v("v", 10.0)]))
        verdict = selection.judge(better | {"blockers": []}, steady, self.policy)
        self.assertTrue(verdict["accept"], verdict["why"])
        self.assertIn("runtime margin", verdict["why"])
        tiny = prof(Report([v("v", 10.001), v("w", 10.001)]), Report([v("v", 10.001)]))  # gain 1e-4 < min_gain
        self.assertFalse(selection.judge(tiny | {"blockers": []}, steady, self.policy)["accept"])

    def test_any_scored_case_dropping_more_than_worst_drop_rejects(self):
        cases = [case("p"), scored("v"), scored("w"), scored("a", ADV_VALIDATION)]
        policy = selection.Policy(min_ordinary=1, min_adversarial=1)
        plan = selection.plan(cases, policy)
        # each profile carries its preselected repeat round (plan task 8: without one the noise is unknown)
        anchor = selection.profile([Report([row("p"), row("v", kind=VALIDATION), row("w", kind=VALIDATION),
                                            row("a", kind=ADV_VALIDATION)]),
                                    Report([row("v", kind=VALIDATION), row("a", kind=ADV_VALIDATION)])],
                                   cases, plan, "maximize", policy)

        def challenger(public, adv):
            return selection.profile([Report([row("p", objective=public), row("v", objective=13.0, kind=VALIDATION),
                                              row("w", objective=13.0, kind=VALIDATION),
                                              row("a", objective=adv, kind=ADV_VALIDATION)]),
                                      Report([row("v", objective=13.0, kind=VALIDATION),
                                              row("a", objective=adv, kind=ADV_VALIDATION)])],
                                     cases, plan, "maximize", policy) | {"blockers": []}

        self.assertTrue(selection.judge(challenger(5.0, 10.0), anchor, policy)["accept"])  # a public drop: weight 0
        exotic = selection.judge(challenger(10.0, 9.4), anchor, policy)  # a 6% drop on an adversarial case
        self.assertFalse(exotic["accept"])
        self.assertIn("worst-case regression on a", exotic["why"])

    def test_screen_uses_development_cases_only(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for name, size in (("small", 10), ("big", 1000), ("val", 5), ("st", 5), ("tr", 50)):
            (tmp / f"{name}.json").write_text("x" * size)
        cases = [case("big", path=str(tmp / "big.json"), limit=60), case("small", path=str(tmp / "small.json"), limit=60),
                 case("val", VALIDATION, path=str(tmp / "val.json"), limit=60),
                 case("st", STRESS, path=str(tmp / "st.json"), limit=60), case("tr", "train", path=str(tmp / "tr.json"), limit=60)]
        cheap = selection.screen_cases(cases, selection.Policy(screen_cases=2))
        self.assertEqual([(c.name, c.time_limit) for c in cheap], [("small", 15), ("tr", 15)])  # never "val"
        short = [case(c.name, c.kind, 5, c.path) for c in cases]
        self.assertEqual(selection.screen_cases(short, selection.Policy()), [])  # 5 s limits: nothing to save
        anchor = Report([row("small", limit=15), row("tr", kind="train", limit=15)])
        lost = selection.screen_verdict(Report([row("small", limit=15), row("tr", "crash", kind="train", limit=15)]),
                                        anchor, cheap, known_feasible=set(), direction="maximize", policy=self.policy)
        self.assertFalse(lost["passed"])
        self.assertIn("['tr']", lost["why"])
        worse = selection.screen_verdict(Report([row("small", objective=9.0, limit=15), row("tr", kind="train", limit=15)]),
                                         anchor, cheap, known_feasible=set(), direction="maximize", policy=self.policy)
        self.assertFalse(worse["passed"])
        self.assertIn("paired score", worse["why"])

    def test_host_slept_rows_are_left_out_of_the_scores(self):
        cases = [scored("v"), scored("w")]
        plan = selection.plan(cases, self.policy)
        runs = [Report([row("v", objective=12.0, kind=VALIDATION), row("w", HOST_SLEPT, kind=VALIDATION)])]
        prof = selection.profile(runs, cases, plan, "maximize", self.policy)
        self.assertAlmostEqual(prof["V"], 1.2)
        self.assertEqual(prof["unmeasured"], 1)
        self.assertEqual(selection.gates(runs, cases, known_feasible={"w"}, sealed=set(), policy=self.policy), [])
        self.assertAlmostEqual(runs[0].quality("maximize", {"v": 10.0, "w": 10.0}), 1.2)

    def test_order_by_quality_then_worst_case_then_margin(self):
        rows = [{"variant": "H", "Q": 1.0500, "worst": 0.90, "margin": 0.5},
                {"variant": "C", "Q": 1.0499, "worst": 0.99, "margin": 0.5},  # within min_gain of H: a tie
                {"variant": "HC", "Q": 1.0200, "worst": 1.00, "margin": 0.9}]
        ordered = selection.order(rows, selection.Policy())
        self.assertEqual([r["variant"] for r in ordered], ["C", "H", "HC"])

    def test_seed_detection_and_seeded_loader(self):
        self.assertFalse(selection.takes_seed(GREEDY))
        seeded = "def solve(instance, time_limit_s, seed=0):\n    return {}\n"
        self.assertTrue(selection.takes_seed(seeded))
        text = engine.compose(seeded, seed=3)
        self.assertIn("solve(instance, int(args.time_limit), seed=3)", text)
        self.assertEqual(engine.compose(seeded), engine.seeded(engine.compose(seeded), None))


class EngineHostSleepTests(unittest.TestCase):
    def setUp(self):
        self.problem = toy_problem()

    def run_with_wall(self, wall) -> RunResult:
        with mock.patch.object(engine, "_wall", side_effect=wall):
            report = engine.evaluate(engine.compose(GREEDY), [self.problem.public[0]], slug=self.problem.slug,
                                     python=algo_python(), checker=self.problem.checker, workers=1)
        return report.results[0]

    def test_a_run_the_host_slept_through_is_repeated(self):
        calls = itertools.count()
        real = time.time
        result = self.run_with_wall(lambda: real() + (100.0 if next(calls) == 1 else 0.0))
        self.assertEqual(result.status, OK)
        self.assertEqual(result.attempts, 2)
        self.assertGreaterEqual(result.slept, 99.0)

    def test_every_attempt_slept_is_host_slept_never_a_timeout(self):
        calls = itertools.count()
        real = time.time
        result = self.run_with_wall(lambda: real() + 100.0 * next(calls))
        self.assertEqual(result.status, HOST_SLEPT)
        self.assertFalse(result.measured)
        self.assertEqual(result.attempts, 1 + engine.HOST_SLEEP_RERUNS)
        self.assertIn("not measured", result.message)
        self.assertEqual(Report([result]).time_share(), 1.0)  # no measured rows

    def test_a_normal_run_reports_no_sleep(self):
        result = engine.evaluate(engine.compose(GREEDY), [self.problem.public[0]], slug=self.problem.slug,
                                 python=algo_python(), checker=self.problem.checker, workers=1).results[0]
        self.assertEqual((result.status, result.attempts), (OK, 1))
        self.assertLess(result.slept, engine.HOST_SLEEP_S)


class EvolveScreenTests(unittest.TestCase):
    def job(self, tmp: Path) -> dict:
        problem = toy_problem()
        cases = [Case(c.name, c.path, 20, c.kind) for c in problem.public] + [
            Case("train-0", problem.public[-1].path, 20, "train")]
        report = engine.evaluate(engine.compose(GREEDY), cases, slug=problem.slug, python=algo_python(),
                                 checker=problem.checker)
        return {"mode": "solver", "slug": problem.slug, "direction": problem.direction, "python": algo_python(),
                "checker": problem.checker, "cases": [c.to_dict() for c in cases], "references": report.objectives(),
                "workers": 2, "seed_program": GREEDY, "out": str(tmp),
                "screen": {"enabled": True, "cases": 1, "share": 0.25, "min_s": 5, "tolerance": 0.02}}

    def test_a_worse_child_is_screened_out_and_a_good_one_runs_in_full(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        job = self.job(tmp)
        self.assertEqual([c.time_limit for c in evolve_eval.screen_cases(job)], [5])
        metrics, artifacts, extra = evolve_eval.evaluate_solver(job, EMPTY)
        self.assertEqual(metrics["screened_out"], 1.0)
        self.assertLess(metrics["combined_score"], 0.5)
        self.assertIn("screened out at reduced limits", artifacts["screen"])
        self.assertEqual(extra["stage"], "screen")
        self.assertEqual(len(extra["report"]), 1)  # the full evaluation was not run
        self.assertTrue((tmp / "evals" / evolve_eval.SCREEN_SEED).is_file())
        twin = GREEDY.replace("room, chosen, value", "room, chosen, value  ")  # same behaviour, new program
        metrics, artifacts, extra = evolve_eval.evaluate_solver(job, twin)
        self.assertNotIn("screened_out", metrics)
        self.assertAlmostEqual(metrics["combined_score"], 1.0)
        self.assertTrue(extra["screen"]["passed"])
        self.assertEqual(len(extra["report"]), 3)

    def test_host_slept_rows_leave_the_denominator(self):
        job = {"references": {"a": 10.0, "b": 10.0}, "direction": "maximize"}
        rep = Report([row("a", objective=10.0), row("b", HOST_SLEPT)])
        metrics, artifacts, _ = evolve_eval.report_metrics(job, rep, 2)
        self.assertEqual(metrics["combined_score"], 1.0)
        self.assertEqual(metrics["host_slept"], 1.0)
        self.assertIn("not measured", artifacts["per_case"])

    def test_a_checker_error_still_scores_zero_in_the_search(self):
        # release decisions hold on a checker error (never a suspension); the search must not reward a program whose
        # output the checker cannot judge: the row stays in the denominator and scores 0
        job = {"references": {"a": 10.0, "b": 10.0}, "direction": "maximize"}
        rep = Report([row("a", objective=10.0), row("b", CHECKER_ERROR)])
        metrics, _, _ = evolve_eval.report_metrics(job, rep, 2)
        self.assertAlmostEqual(metrics["combined_score"], 0.5)
        self.assertNotIn("host_slept", metrics)


class PlateauTests(unittest.TestCase):
    def result(self, scores, seed=1.0, stop="plateau", status="done", feasible=1.0):
        return {"status": status, "seed": {"metrics": {"combined_score": seed, "time_share": 0.01}},
                "programs": [{"metrics": {"combined_score": s, "feasible": feasible}} for s in scores],
                "phases": [{"name": "parameters", "stop": "plateau", "children": 6, "seconds": 60},
                           {"name": "components", "stop": stop, "children": 6, "seconds": 60}],
                "evaluated": len(scores), "calls": 12}

    def decide(self, info, **kw):
        args = dict(left_s=3000, window_s=3600, calls_left=20, restarts=0, max_restarts=2, patience=6,
                    iterations=26, harder_possible=True, harder_done=False) | kw
        return plateau.decide(info, **args)

    def test_flat_search_gets_harder_cases_then_stops_with_spare_time_to_selection(self):
        info = plateau.assess(self.result([1.0, 1.0, 1.0]))
        self.assertTrue(info["flat"])
        first = self.decide(info)
        self.assertEqual(first["action"], "harder")
        self.assertIn("do not discriminate", first["why"])
        again = self.decide(info, harder_done=True, restarts=1)
        self.assertEqual(again["action"], "stop")
        self.assertTrue(again["spare"])
        self.assertIn("go to selection", again["why"])

    def test_signal_restarts_at_the_untried_level_then_stops(self):
        info = plateau.assess(self.result([1.02, 1.0, 0.7]))
        self.assertFalse(info["flat"])
        decision = self.decide(info)
        self.assertEqual((decision["action"], decision["level"]), ("restart", "strategy"))
        self.assertEqual(self.decide(info, restarts=2)["action"], "stop")
        self.assertEqual(self.decide(info, calls_left=1)["action"], "stop")
        short = self.decide(info, left_s=100)
        self.assertEqual(short["action"], "stop")
        self.assertIn("a useful restart needs about", short["why"])
        self.assertEqual(self.decide(plateau.assess(self.result([1.02], stop="deadline")))["action"], "stop")


class ReleaseLedgerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-rel-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = config.load()
        self.settings.root = self.root

    def test_publish_keep_out_rollback_and_byte_identity(self):
        s = self.settings
        one = release.publish(s, "alpha", "print(1)\n", info={"candidate": "c1", "why": "first"})
        self.assertEqual(release.pointer(s, "alpha").read_bytes(), b"print(1)\n")
        with self.assertRaises(release.Conflict):
            release.publish(s, "alpha", "print(2)\n", info={}, expected=None)  # v1 is current now
        two = release.publish(s, "alpha", "print(2)\n", info={"candidate": "c2"}, expected=one["version"])
        kept = release.keep_out(s, "alpha", "print(3)\n", info={"candidate": "c3", "why": "lost"})
        self.assertEqual(release.pointer(s, "alpha").read_bytes(), b"print(2)\n")
        ledger = release.load(s, "alpha")
        self.assertEqual([v["status"] for v in ledger["versions"]], ["superseded", "current", "kept_out"])
        self.assertEqual(kept["version"], "v3")
        back = release.rollback(s, "alpha", why="post-release check failed")
        self.assertEqual(back["version"], "v1")
        self.assertEqual(release.pointer(s, "alpha").read_bytes(), b"print(1)\n")
        self.assertEqual(release.load(s, "alpha")["versions"][1]["status"], "rolled_back")
        with self.assertRaises(release.NoTarget):
            release.rollback(s, "alpha", why="again")  # v2 was rolled back: nothing earlier than v1
        self.assertEqual(release.sha256((release.folder(s, "alpha") / "v2" / "solve.py").read_bytes()), two["sha256"])

    def test_verify_detects_and_repairs_a_tampered_pointer(self):
        s = self.settings
        release.publish(s, "alpha", "print(1)\n", info={})
        release.pointer(s, "alpha").write_text("print('edited')\n")
        check = release.verify(s, "alpha")
        self.assertFalse(check["ok"])
        self.assertIn("differs from v1", check["problems"][0])
        fixed = release.verify(s, "alpha", repair=True)
        self.assertIn("rewrote", fixed["repaired"])
        self.assertTrue(release.verify(s, "alpha")["ok"])

    def test_a_pointer_from_before_the_ledger_is_adopted_as_legacy(self):
        s = self.settings
        release.pointer(s, "alpha").parent.mkdir(parents=True)
        release.pointer(s, "alpha").write_text("print('old')\n")
        entry = release.current(s, "alpha")
        self.assertEqual((entry["version"], entry["origin"]), ("v1", "legacy"))
        self.assertEqual(release.pointer(s, "alpha").read_text(), "print('old')\n")

    def test_post_check_replays_the_submitted_file(self):
        s = self.settings
        problem = toy_problem()
        release.publish(s, problem.slug, engine.compose(GREEDY), info={})
        good = release.post_check(s, problem.slug, problem, algo_python())
        self.assertTrue(good["ok"], good)
        self.assertEqual(set(good["public"]), {c.name for c in problem.public})
        release.publish(s, problem.slug, engine.compose("def solve(instance, time_limit_s):\n    raise SystemExit(3)\n"),
                        info={}, expected="v1")
        bad = release.post_check(s, problem.slug, problem, algo_python())
        self.assertFalse(bad["ok"])
        self.assertEqual(release.load(s, problem.slug)["versions"][1]["post_checks"][0]["ok"], False)

    def test_cli_list_show_rollback_verify_and_adopt(self):
        s = self.settings
        release.publish(s, "alpha", "print(1)\n", info={"candidate": "c1"})
        release.publish(s, "alpha", "print(2)\n", info={"candidate": "c2"}, expected="v1")
        run_dir = self.root / "runs" / "alpha" / "old"
        (run_dir / "release").mkdir(parents=True)
        (run_dir / "release" / "solve.py").write_text("print(0)\n")
        (run_dir / "release" / "release.json").write_text(json.dumps(
            {"passed": True, "sha256": release.sha256("print(0)\n"), "candidate": "c0", "origin": "A2"}))
        with mock.patch.object(config, "load", return_value=s), mock.patch("builtins.print") as shown:
            release.main(["list"])
            release.main(["show", "alpha", "v1"])
            release.main(["rollback", "alpha", "--why", "testing"])
            release.main(["verify", "alpha"])
            release.main(["adopt", "alpha", str(run_dir / "release" / "solve.py"), "--run-dir", str(run_dir)])
        text = "\n".join(str(c.args[0]) for c in shown.call_args_list)
        self.assertIn("alpha: current v2", text)
        self.assertIn("current is now v1", text)
        self.assertIn("adopted as v3 (kept_out)", text)
        self.assertEqual(release.pointer(s, "alpha").read_text(), "print(1)\n")
        # a kept-out version put in front by hand supersedes the current one, which stays a rollback target
        release.rollback(s, "alpha", to="v3", why="manual", actor="cli")
        self.assertEqual(release.get(s, "alpha", "v1")["status"], "superseded")
        self.assertEqual(release.rollback(s, "alpha", why="back")["version"], "v1")
        self.assertEqual(release.get(s, "alpha", "v3")["status"], "rolled_back")
        self.assertEqual(release.pointer(s, "alpha").read_text(), "print(1)\n")


class PipelineTests(unittest.TestCase):
    def test_no_barrier_between_problems(self):
        events, lock = [], threading.Lock()

        def runner(slug, phase, **kw):
            with lock:
                events.append(("start", slug, phase, time.monotonic()))
            time.sleep(1.0 if (slug, phase) == ("slow", "baseline") else 0.05)
            with lock:
                events.append(("end", slug, phase, time.monotonic()))
            return 0

        codes = run.run_pipeline(["baseline", "improve"], ["slow", "fast"], root=Path("."), runs_dir=Path("."),
                                 run_ids={"slow": "r", "fast": "r"}, python="py", data=None, sets=[],
                                 concurrency=2, phase_runner=runner)
        self.assertEqual(codes, {"slow": {"baseline": 0, "improve": 0}, "fast": {"baseline": 0, "improve": 0}})
        at = {(e[0], e[1], e[2]): e[3] for e in events}
        self.assertLess(at[("end", "fast", "improve")], at[("end", "slow", "baseline")])  # no global barrier
        self.assertGreater(at[("start", "slow", "improve")], at[("end", "slow", "baseline")])  # own order kept

    def test_unique_summary_paths_and_run_ids(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        first, second = run.unique_path(tmp, "summary-x"), run.unique_path(tmp, "summary-x")
        self.assertNotEqual(first, second)
        self.assertEqual(second.name, "summary-x-2.json")
        ids1 = run.reserve_run_ids(tmp, ["alpha"], "20261220-021806")
        ids2 = run.reserve_run_ids(tmp, ["alpha"], "20261220-021806")
        self.assertEqual((ids1["alpha"], ids2["alpha"]), ("20261220-021806", "20261220-021806-2"))


if __name__ == "__main__":
    unittest.main()
