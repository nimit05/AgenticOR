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
from fora.types import HOST_SLEPT, OK, PUBLIC, STRESS, TIMEOUT, VALIDATION, Case, Report, RunResult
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


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.policy = selection.Policy(threshold=0.001)

    def test_case_classes_and_weights(self):
        self.assertEqual(selection.case_class(case("adv-validation-k0-1", VALIDATION)), "adversarial")
        self.assertEqual(selection.case_class(case("validation-k0-1", VALIDATION)), "validation")
        self.assertEqual(self.policy.weight(case("adv-validation-k0-1", VALIDATION)), 0.25)
        cases = [case("p"), case("adv-validation-x", VALIDATION)]
        prof = selection.profile([Report([row("p", objective=12.0), row("adv-validation-x", objective=5.0,
                                                                         kind=VALIDATION)])],
                                 cases, {"p": 10.0, "adv-validation-x": 10.0}, {}, "maximize", self.policy)
        self.assertAlmostEqual(prof["mean"], (1.0 * 1.2 + 0.25 * 0.5) / 1.25, places=6)
        self.assertEqual(prof["worst"], 0.5)

    def test_configured_weights_from_fora_toml_section(self):
        settings = config.load(overrides={"selection": {"weights": {"adversarial": 0.5}, "repeats": 3}})
        policy = selection.Policy.from_settings(settings)
        self.assertEqual(policy.weights["adversarial"], 0.5)
        self.assertEqual(policy.weights["public"], 1.0)
        self.assertEqual(policy.repeats, 3)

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

    def test_judge_requires_a_gain_above_the_run_to_run_noise(self):
        cases = [case("p"), case("q")]
        anchor = selection.profile([Report([row("p"), row("q")]), Report([row("p", objective=10.8)])], cases,
                                   {"p": 10.0, "q": 10.0}, {}, "maximize", self.policy)
        better = selection.profile([Report([row("p", objective=10.3), row("q", objective=10.3)]),
                                    Report([row("p", objective=10.3)])], cases, {"p": 10.0, "q": 10.0}, {},
                                   "maximize", self.policy)
        verdict = selection.judge(better | {"blockers": []}, anchor, self.policy)
        self.assertFalse(verdict["accept"])
        self.assertIn("run-to-run noise", verdict["why"])
        self.assertGreater(verdict["required"], self.policy.threshold)
        steady = selection.profile([Report([row("p"), row("q")]), Report([row("p")])], cases,
                                   {"p": 10.0, "q": 10.0}, {}, "maximize", self.policy)
        verdict = selection.judge(better | {"blockers": []}, steady, self.policy)
        self.assertTrue(verdict["accept"], verdict["why"])
        self.assertIn("runtime margin", verdict["why"])

    def test_worst_case_drop_is_scaled_by_class_weight(self):
        cases = [case("p"), case("v", VALIDATION), case("adv-validation-x", VALIDATION)]
        refs = {"p": 10.0, "v": 10.0, "adv-validation-x": 10.0}
        anchor = selection.profile([Report([row("p"), row("v", kind=VALIDATION), row("adv-validation-x", kind=VALIDATION)])],
                                   cases, refs, {}, "maximize", self.policy)

        def challenger(v, adv):
            return selection.profile([Report([row("p", objective=13.0), row("v", objective=v, kind=VALIDATION),
                                              row("adv-validation-x", objective=adv, kind=VALIDATION)])],
                                     cases, refs, {}, "maximize", self.policy) | {"blockers": []}

        exotic = selection.judge(challenger(10.0, 8.5), anchor, self.policy)  # 15% drop on an adversarial twin
        self.assertTrue(exotic["accept"], exotic["why"])
        ordinary = selection.judge(challenger(8.5, 10.0), anchor, self.policy)  # 15% drop on a validation case
        self.assertFalse(ordinary["accept"])
        self.assertIn("worst-case regression on v", ordinary["why"])

    def test_screen_verdict_and_screen_cases(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for name, size in (("small", 10), ("big", 1000), ("val", 50), ("st", 5)):
            (tmp / f"{name}.json").write_text("x" * size)
        cases = [case("big", path=str(tmp / "big.json"), limit=60), case("small", path=str(tmp / "small.json"), limit=60),
                 case("val", VALIDATION, path=str(tmp / "val.json"), limit=60),
                 case("st", STRESS, path=str(tmp / "st.json"), limit=60)]
        cheap = selection.screen_cases(cases, selection.Policy(screen_cases=2))
        self.assertEqual([(c.name, c.time_limit) for c in cheap], [("small", 15), ("val", 15)])
        short = [case(c.name, c.kind, 5, c.path) for c in cases]
        self.assertEqual(selection.screen_cases(short, selection.Policy()), [])  # 5 s limits: nothing to save
        anchor = Report([row("small", limit=15), row("val", kind=VALIDATION, limit=15)])
        lost = selection.screen_verdict(Report([row("small", limit=15), row("val", "crash", kind=VALIDATION, limit=15)]),
                                        anchor, cheap, known_feasible=set(), direction="maximize", policy=self.policy)
        self.assertFalse(lost["passed"])
        self.assertIn("missing outputs ['val']", lost["why"])
        worse = selection.screen_verdict(Report([row("small", objective=9.0, limit=15), row("val", kind=VALIDATION, limit=15)]),
                                         anchor, cheap, known_feasible=set(), direction="maximize", policy=self.policy)
        self.assertFalse(worse["passed"])
        self.assertIn("paired score", worse["why"])

    def test_host_slept_rows_are_left_out_pairwise(self):
        cases = [case("p"), case("q")]
        runs = [Report([row("p", objective=12.0), row("q", HOST_SLEPT)])]
        prof = selection.profile(runs, cases, {"p": 10.0, "q": 10.0}, {}, "maximize", self.policy)
        self.assertAlmostEqual(prof["mean"], 1.2)
        self.assertEqual(prof["unmeasured"], 1)
        self.assertEqual(selection.gates(runs, cases, known_feasible={"q"}, sealed=set(), policy=self.policy), [])
        self.assertAlmostEqual(runs[0].quality("maximize", {"p": 10.0, "q": 10.0}), 1.2)

    def test_order_prefers_the_worst_case_within_the_quality_band(self):
        rows = [{"variant": "H", "mean": 1.0500, "worst": 0.90, "margin": 0.5},
                {"variant": "C", "mean": 1.0495, "worst": 0.99, "margin": 0.5},
                {"variant": "HC", "mean": 1.0200, "worst": 1.00, "margin": 0.9}]
        ordered = selection.order(rows, selection.Policy(threshold=0.001))
        self.assertEqual([r["variant"] for r in ordered], ["C", "H", "HC"])

    def test_seed_detection_and_seeded_loader(self):
        self.assertFalse(selection.takes_seed(GREEDY))
        seeded = "def solve(instance, time_limit_s, seed=0):\n    return {}\n"
        self.assertTrue(selection.takes_seed(seeded))
        text = engine.compose(seeded, seed=3)
        self.assertIn("solve(_instance, int(_args.time_limit), seed=3)", text)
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
