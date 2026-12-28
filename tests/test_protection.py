"""Protection of good solvers (docs/PROTECTION.md): extreme cases advise, champions stay, objections are demonstrated."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import champions, changes, combined, config, docker_gate, engine, fallback, feasibility, paired, registry, required, selection
from fora.agents import a5_checker as a5
from fora.types import (ADV_VALIDATION, CRASH, INFEASIBLE, OK, PASS, REGRESSION, REVISE, STRESS, TINY, VALIDATION,
                        Candidate, Case, Report, RunResult)
from tests.support import toy_problem
from tests.test_changes import Team, verdict

FEASIBLE = {"feasible": True, "witness_objective": 10.0}
REAL_EVALUATE = engine.evaluate
DEFEAT = FEASIBLE | {"defeat": "failed", "source": "A6"}


def row(case: Case, status: str = OK, objective: float | None = 10.0) -> RunResult:
    return RunResult(case=case.name, kind=case.kind, status=status, message="", seconds=0.1, limit=case.time_limit,
                     objective=objective if status == OK else None, claimed=None, checked=True)


class ExtremeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-protect-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.path = toy_problem().public[0].path

    def case(self, name: str, kind: str = REGRESSION, **expected) -> Case:
        return Case(name, self.path, 5, kind, expected=expected or None)

    def test_only_cases_made_to_defeat_a_solver_are_extreme(self):
        extreme = [self.case("s", STRESS), self.case("a", ADV_VALIDATION), self.case("d", **DEFEAT),
                   self.case("r", **FEASIBLE, disclosed_from="adv-12")]
        plain = [self.case("t", TINY, **FEASIBLE), self.case("v", VALIDATION, **FEASIBLE),
                 self.case("k", **FEASIBLE, disclosed_from="val-12"), self.case("w", **FEASIBLE), toy_problem().public[0]]
        marked = feasibility.advise([*extreme, *plain])
        self.assertEqual([feasibility.advisory(c) for c in marked], [True] * 4 + [False] * 5)
        self.assertEqual(marked[4:], plain)  # untouched

    def test_an_extreme_failure_blocks_nowhere_and_an_ordinary_one_everywhere(self):
        hard, plain = feasibility.advise([self.case("d", **DEFEAT), self.case("k", **FEASIBLE)])
        policy = selection.Policy()
        for case, blocks in ((hard, False), (plain, True)):
            for status in (INFEASIBLE, CRASH):
                report = Report([row(case, status)])
                found = selection.gates([report], [case], known_feasible={case.name}, sealed=set(), policy=policy,
                                        direction="maximize")
                self.assertEqual(bool(found), blocks)
                self.assertEqual(bool(selection.feasibility_failures([report], [case], known_feasible={case.name},
                                                                     direction="maximize")), blocks)
                self.assertEqual(fallback.row_of("x", [report], [case], direction="maximize",
                                                 known_feasible={case.name})["blocking_count"], int(blocks))
                advice = {case.name} if feasibility.advisory(case) else set()
                self.assertEqual(docker_gate.verdict(report, emulated=False, advisory=advice)[0],
                                 "fail" if blocks else "pass")
                _, issues = a5._classify(row(case, status), case, None, "maximize", "A2", False)
                self.assertTrue(issues)  # reported either way
                self.assertEqual(a5._decide(issues), REVISE if blocks else PASS)

    def test_the_setting_decides(self):
        for sets, advised in (({"enabled": True}, True), ({"enabled": True, "extremes": "block"}, False), ({}, False)):
            settings = config.load(overrides={"combined": sets})
            self.assertEqual(combined.advisory(settings), advised)
            self.assertEqual(paired.promotion_policy(settings).advisory, advised)
        with self.assertRaises(ValueError):
            combined.policy(config.load(overrides={"combined": {"extremes": "sometimes"}}))

    def test_a_loss_on_an_adversarial_case_counts_in_the_mean_but_is_no_veto(self):
        def profile(v, a, spread=0.0):
            return {"V": v, "Q": 0.7 * v + 0.3 * a, "noise": {}, "worst": min(v, a), "margin": 0.5, "per_case": {
                "v": {"group": selection.ORDINARY, "score": v, "range": spread},
                "a": {"group": selection.ADVERSARIAL, "score": a}}}
        policy = selection.Policy(worst_drop=0.01, advisory=True)
        self.assertTrue(selection.judge(profile(1.1, 0.9), profile(1.0, 1.0), policy)["accept"])
        self.assertFalse(selection.judge(profile(1.1, 0.0), profile(1.0, 1.0), policy)["accept"])  # Q falls
        self.assertFalse(selection.judge(profile(1.1, 0.9), profile(1.0, 1.0), replace(policy, advisory=False))["accept"])


class ProtectedDefaultTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "project"
        root.mkdir()
        self.settings = replace(config.load(), root=root)
        self.manifest = json.loads((config.ROOT / "benchmarks/protected/manifest.json").read_text())
        self.target = root.parent.resolve() / "registry-protected"
        for folder in ("champions", "protected"):
            shutil.copytree(config.ROOT / "benchmarks" / folder, root / "benchmarks" / folder)
        default = mock.patch.object(registry, "DEFAULT_PATH", registry.SHARED_DEFAULT)
        default.start()
        self.addCleanup(default.stop)

    def test_clean_setup_and_repeated_setup_preserve_all_decisions(self):
        self.assertEqual(champions.init_default(self.settings), self.target)
        self.assertEqual(len(self.manifest), 8)
        for entry in self.manifest.values():
            key = entry["key"]
            view = registry.view(self.settings, key)
            self.assertEqual(view["incumbent"], entry["incumbent"])
            protected = registry.protected(registry.home(self.settings, key))
            for sha in {entry["champion"], entry["incumbent"], entry.get("previous", entry["champion"])}:
                self.assertIn(sha, protected)
                self.assertIn(sha, view["eligible"])
                self.assertNotIn(sha, view["suspended"])
                self.assertEqual(registry.sha256(registry.solver_bytes(self.settings, key, sha)), sha)
        stock = self.manifest["stocksim2026"]
        self.assertNotEqual(stock["champion"], stock["incumbent"])
        registry.protect(self.settings, stock["key"], stock["champion"], why="later decision")
        champions.init_default(self.settings)
        self.assertEqual(registry.view(self.settings, stock["key"])["incumbent"], stock["champion"])

    def test_wrong_bytes_or_incomplete_source_do_not_install_a_partial_default(self):
        path = self.settings.root / "benchmarks/protected/stocksim2026/solve.py"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            champions.init_default(self.settings)
        self.assertFalse(self.target.exists())
        source = self.settings.root / "empty"
        source.mkdir()
        with self.assertRaisesRegex(ValueError, "source incumbent"):
            champions.init_default(self.settings, source)
        self.assertFalse(self.target.exists())

    def test_updated_controls_remain_editable_and_working_copy_is_not_promoted(self):
        champions.init_default(self.settings)
        for slug in ("barnhart2000", "stocksim2026", "wang2019_lmts"):
            entry = self.manifest[slug]
            key, sha = entry["key"], entry["incumbent"]
            file = registry.record_dir(self.settings, key, sha) / "parent/candidate.json"
            candidate = Candidate.from_dict(json.loads(file.read_text()))
            self.assertEqual(registry.sha256(engine.compose(candidate.solver).encode()), sha)
            if entry.get("working"):
                file = self.settings.root / "benchmarks/protected" / slug / "working.py"
                self.assertEqual(registry.sha256(file.read_bytes()), entry["working"])
                self.assertNotIn(entry["working"], registry.view(self.settings, key)["eligible"])

    def test_stale_update_cannot_replace_a_newer_operator_choice(self):
        champions.init_default(self.settings)
        stock = self.manifest["stocksim2026"]
        key = stock["key"]
        token = registry.view(self.settings, key)["token"]
        registry.protect(self.settings, key, stock["previous"], why="operator choice")
        with self.assertRaisesRegex(registry.Refused, "changed"):
            registry.protect(self.settings, key, stock["incumbent"], why="old update", expected_token=token)
        self.assertEqual(registry.view(self.settings, key)["incumbent"], stock["previous"])

    def test_environment_override_is_never_seeded(self):
        custom = self.settings.root / "isolated"
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(custom)}):
            with self.assertRaisesRegex(ValueError, "override"):
                champions.init_default(self.settings)
        self.assertFalse(custom.exists())
        self.assertFalse(self.target.exists())


class ChampionTests(unittest.TestCase):
    def setUp(self):
        self.t = Team(self)
        self.key, self.settings = self.t.key, self.t.base
        self.old = self.t.publish("# old\n", registry.INDEPENDENT)
        self.path = self.t.problem.public[0].path

    def view(self):
        return registry.view(self.settings, self.key)

    def test_a_suspended_solver_becomes_the_champion_and_stays_it(self):
        hard = Case("hard", self.path, 5, REGRESSION, expected={"feasible": True})
        registry.suspend(self.settings, self.key, self.old, why="failed hard", witnesses=[hard])
        self.assertIsNone(self.view()["incumbent"])
        registry.protect(self.settings, self.key, self.old, why="chosen")
        self.assertEqual(self.view()["incumbent"], self.old)
        generation = self.view()["generation"]
        registry.protect(self.settings, self.key, self.old, why="again")  # idempotent
        self.assertEqual(self.view()["generation"], generation)
        registry.suspend(self.settings, self.key, self.old, why="failed it again", witnesses=[hard])
        self.assertEqual(self.view()["incumbent"], self.old)
        self.assertEqual(len(registry.failures(self.settings, self.key, self.old)), 1)  # still on record
        registry.suspend(self.settings, self.key, self.old, why="public", witnesses=[self.t.problem.public[0]])
        self.assertIsNone(self.view()["incumbent"])

    def test_an_unqualified_champion_without_source_is_still_the_control(self):
        """StockSim, 27 December: its champion failed one oversized saved case and left the final comparison."""
        def pin(name):
            folder = self.settings.runs_dir / self.t.problem.slug / name
            folder.mkdir(parents=True)
            found = paired.pin_incumbent(self.settings, self.t.problem, folder, python="python3", qualify=False,
                                         log=lambda *_: None)
            return found | {"editable": False, "qualified": False}
        self.assertEqual(paired.starting_points(self.settings, pin("before"))["control"], 0)
        registry.protect(self.settings, self.key, self.old, why="chosen")
        champion = pin("after")
        self.assertEqual(paired.starting_points(self.settings, champion)["control"], 1)
        self.assertEqual(paired.starting_points(self.settings, champion | {"suspended": True})["control"], 0)

    def test_a_better_solver_replaces_the_champion_which_stays_eligible(self):
        registry.protect(self.settings, self.key, self.old, why="chosen")
        new = self.t.publish("# new\n", registry.INDEPENDENT)
        self.assertEqual(self.view()["incumbent"], new)
        self.assertIn(self.old, self.view()["eligible"])

    def test_an_unknown_solver_is_refused(self):
        with self.assertRaises(registry.Refused):
            registry.protect(self.settings, self.key, "0" * 64, why="chosen")

    def test_old_a6_probes_get_their_origin_back_and_other_cases_do_not(self):
        base = json.loads(Path(self.path).read_text())
        rows = {"adv1-k2-35620758": {"feasible": True, "class": "infeasible"},  # an A6 probe that lost its origin
                "hard-k2-90523508": {"feasible": True, "suite_id": "adv-0fb88c7bf110"},  # an adversarial suite's case
                "val-k0-80392144": {"feasible": True, "suite_id": "val-c0f752247413", "class": "empty"},
                "counterexample": {"feasible": True, "class": "infeasible"}}
        for i, (name, expected) in enumerate(rows.items()):
            path = self.settings.root / f"{name}.json"
            path.write_text(json.dumps(base | {"capacity": 100 + i}))
            registry.add_regressions(self.settings, self.key, [Case(name, str(path), 5, REGRESSION, expected=expected)],
                                     why="test")
        blocking = lambda: {r["source"] for r in registry.regression_rows(self.settings, self.key) if feasibility.blocks(
            feasibility.advise([Case(r["name"], r["path"], 5, REGRESSION, expected=r["expected"])])[0])}
        self.assertEqual(blocking(), {"adv1-k2-35620758", "val-k0-80392144", "counterexample"})
        before = self.view()["generation"]
        found = registry.mark_probes(self.settings, self.key, dry_run=True)
        self.assertEqual((len(found), self.view()["generation"]), (1, before))
        self.assertEqual(registry.mark_probes(self.settings, self.key), found)
        self.assertEqual(blocking(), {"val-k0-80392144", "counterexample"})
        self.assertGreater(self.view()["generation"], before)
        self.assertEqual(registry.mark_probes(self.settings, self.key), [])  # idempotent
        suite = registry.regression_suite(self.settings, self.key)
        self.assertEqual((len(suite["cases"]), suite["missing"]), (4, []))  # nothing is dropped, the seal still holds

    def test_the_required_list_marks_the_registrys_extreme_cases(self):
        hard = Case("hard", self.path, 5, REGRESSION, expected={"feasible": True, "defeat": "failed"})
        registry.add_regressions(self.settings, self.key, [hard], why="test")
        cases, record = required.build(self.t.problem, self.settings, [])
        self.assertEqual([feasibility.advisory(c) for c in cases], [True])
        self.assertEqual(required.verify(cases, record), [])


class ObjectionTests(unittest.TestCase):
    """A change reviewer's refusal blocks only when an input it gave makes the program fail."""

    def setUp(self):
        self.t = Team(self)
        self.t.kit = self.t.run_.kit = replace(self.t.kit, verifier="")
        public = json.loads(Path(self.t.problem.public[0].path).read_text())
        self.instance = public | {"capacity": 13}
        body = ("def solve(instance, time_limit_s):\n    if instance['capacity'] == 13:\n        raise ValueError('13')\n"
                "    return {'objective_value': 0, 'chosen': []}\n")
        self.cand = Candidate(solver=body, origin="A2")
        patcher = mock.patch.object(engine, "evaluate", REAL_EVALUATE)  # the harness only pretends to run solvers
        patcher.start()
        self.addCleanup(patcher.stop)

    def review(self, decision, instance):
        finding = {"observation": "it cannot take capacity 13", "severity": "critical", "instance": instance}
        self.t.model.change = lambda messages, model: verdict(messages, decision=decision, findings=[finding])
        return self.t.review("opus", self.cand)

    def test_an_objection_without_a_failing_case_is_recorded_beside_a_pass(self):
        for decision in (REVISE, "HOLD"):
            for instance in (None, self.instance | {"capacity": 12}):
                job, review = self.review(decision, instance)
                self.assertEqual(review.decision, PASS)
                self.assertEqual(review.evidence["objection"]["decision"], decision)
                self.assertTrue(any("Undemonstrated objection" in u for u in review.untested))
        self.t.accept("opus", self.cand, job=job, review=review)
        self.assertEqual(self.t.ledger.coverage(changes.sha256(engine.compose(self.cand.solver, None))).problems, ())

    def test_a_demonstrated_objection_blocks_and_leaves_its_case(self):
        job, review = self.review(REVISE, self.instance)
        self.assertEqual(review.decision, REVISE)
        self.assertEqual(len(review.evidence["regression_cases"]), 1)
        with self.assertRaises(changes.Refused):
            self.t.accept("opus", self.cand, job=job, review=review)


if __name__ == "__main__":
    unittest.main()
