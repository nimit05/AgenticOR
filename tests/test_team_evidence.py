"""The evidence of a combined run (fora/team_evidence.py, docs/COMBINED.md), offline: the toy knapsack, a fake model
that answers by role and model, the real engine, verifier processes, suite store and coordinator state.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_team_evidence.py' -v
"""

import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import combined, config, coordinator, llm, recompute, suites, tasks
from fora import team_evidence as te
from fora.agents import a5_checker as a5
from fora.agents import a6_adversary as a6
from fora.types import (CHECKER_ERROR, CRASH, INFEASIBLE, OK, PASS, REGRESSION, STRESS, TIMEOUT, TRAIN, BudgetExceeded,
                        Candidate, Case, Kit, Report, RunResult)
from tests.support import as_json, fenced, make_ctx, toy_problem
from tests.test_a5_checker import CRASHING_TINY, GOOD_TINY, GOOD_VERIFIER, STRICT_VERIFIER, kit_reply
from tests.test_a6_adversary import ANALYSIS, FRAGILE, KNOB_GEN, QUICK, TRAIN_KNOBS

PAIR = config.paired_pair({})
SIDE = {model: side for side, model in PAIR.items()}
KNOBS = [{"size": 0.1, "density": 0.5, "tightness": 0.5, "hardness": 0.5, "features": "all"}]
# One generator per role and side: the same contract, another construction, so no two share a fingerprint.
SHIFTS = {"a5:stress": 1, "a5:validation": 2, "a5:adversarial": 3, "a6": 4, "generator": 4}
OVERFILL = ("def solve(instance, time_limit_s):\n    chosen = [i['id'] for i in instance['items']]\n"
            "    return {'objective_value': float(sum(i['value'] for i in instance['items'])), 'chosen': chosen}\n")
GREEDY = FRAGILE.replace("> 150", "> 10**9")


def generator(role: str, side: str) -> str:
    shift = SHIFTS[role] + (10 if side == "gpt" else 0)
    seeded = "    rng = random.Random(seed)\n"
    return KNOB_GEN.replace(seeded, seeded + "    rng.random()\n" * shift) + f"\n# {role} by {side}\n"


class Base(unittest.TestCase):
    checker = True

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-team-evidence-")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(llm.set_responder, None)
        env = mock.patch.dict(os.environ, {"FORA_REGISTRY": str(self.tmp / "registry")})
        env.start()
        self.addCleanup(env.stop)
        recompute._examined.clear()
        self.problem = toy_problem() if self.checker else replace(toy_problem(), checker=None)
        self.verifier = {"opus": GOOD_VERIFIER, "gpt": GOOD_VERIFIER + "\n# written by gpt\n"}
        self.tiny = {"opus": GOOD_TINY + "\n# tiny by opus\n", "gpt": GOOD_TINY + "\n# tiny by gpt\n"}
        self.down: set = set()  # (role, side) that gives no answer
        self.requests: list[tuple[str, str, str]] = []
        self.lock = threading.Lock()

    def respond(self, role, messages, model):
        side = SIDE[model]
        with self.lock:
            self.requests.append((role, side, json.dumps(messages)))
        if (role.split(":")[0], side) in self.down:
            raise AssertionError(f"{role} is down")
        if role.startswith("a5:verifier"):
            return kit_reply(self.verifier[side])
        if role.startswith("a5:tiny"):
            return fenced(self.tiny[side])
        if role.startswith("a5:audit"):
            return as_json({"verdict": "unclear", "requirement": "I1", "explanation": "scripted"})
        if role.startswith("audit"):
            return as_json({"decision": PASS, "findings": [], "summary": "the tests follow the statement"})
        if role.startswith("a6:analysis"):
            return ANALYSIS
        if role.startswith("a6:adversary"):
            return as_json({"probes": [{"size": 1.0, "density": 1.0, "tightness": 1.0}], "why": "large"})
        return fenced(generator(role if role in SHIFTS else role.split(":")[0], side))

    def team(self, run_id: str = "R1", **data) -> coordinator._Run:
        settings = {"train": TRAIN_KNOBS, "adversary": QUICK} | data
        ctx = make_ctx(self.respond, tmp=self.tmp / "runs" / "toyknap" / run_id / combined.TEAM,
                       overrides={"data": settings})
        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        ctx.settings.root = self.tmp
        ctx.settings.extra["track"] = combined.TEAM
        return coordinator._Run(self.problem, te.private_context(ctx))

    def prompts(self, side: str) -> str:
        return "\n".join(text for role, who, text in self.requests if who == side and role.startswith("a5"))

    def witnessed(self, name: str, capacity: int = 10, *, limit: int = 5, chosen=(1,), kind=REGRESSION) -> Case:
        """A small case whose witness takes `chosen` of two items (weight 6, value 7 each)."""
        folder = self.tmp / "own"
        folder.mkdir(exist_ok=True)
        path, witness = folder / f"{name}.json", folder / f"{name}.witness.json"
        path.write_text(json.dumps({"capacity": capacity,
                                    "items": [{"id": i, "weight": 6, "value": 7} for i in (1, 2)]}))
        witness.write_text(json.dumps({"objective_value": 7.0 * len(chosen), "chosen": list(chosen)}))
        return Case(name, str(path), limit, kind, expected={"feasible": True, "witness": str(witness),
                                                            "witness_objective": 7.0 * len(chosen)})

    def row(self, case, status=OK, objective=7.0, limit=None) -> RunResult:
        return RunResult(case=case.name, kind=case.kind, status=status, message="", seconds=0.1, claimed=objective,
                         objective=objective if status == OK else None, limit=limit or case.time_limit, checked=True)


class PrepareTests(Base):
    def test_same_family_substitutions_cannot_write_or_audit_a_verifier(self):
        run = self.team()
        te.prepare(run)
        session = te._session(run, "gpt")
        other = run.ctx.run_dir.parent / combined.VERIFIERS["opus"]
        session.st["paired"]["audit"]["auditor"] = ["claude-other"]
        with mock.patch.object(te.tracks, "models_used", return_value=["gpt-other"]):
            te._self_test(session, other)
        reason = te.defects(other.parent)["gpt"]
        self.assertIn("gpt-other", reason)
        self.assertIn("claude-other", reason)

    def test_conflicting_kit_copies_and_incomplete_self_tests_are_defects(self):
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        folder = root / "verify-gpt"
        copy = folder / coordinator.KIT
        original = copy.read_bytes()
        for changed in ("{", json.dumps(replace(a5.load_kit(folder), tiny=[]).to_dict())):
            copy.write_text(changed)
            self.assertIn("differs", te.defects(root)["gpt"])
        copy.write_bytes(original)
        test = folder / te.SELF_TEST
        record = json.loads(test.read_text())
        del record["failed"]
        test.write_text(json.dumps(record))
        self.assertIn("self-test result", te.defects(root)["gpt"])

    def test_two_isolated_audited_sessions_one_kit_and_nothing_private_in_the_team_folder(self):
        run = self.team()
        kit = te.prepare(run)
        root = run.ctx.run_dir.parent
        self.assertEqual(te.defects(root), {"opus": "", "gpt": ""})
        self.assertEqual(te.holds(root, self.problem), [])
        self.assertEqual(run.ctx.kit_runs, (root / "verify-opus", root / "verify-gpt"))
        # isolation: no text of one session in the other's prompts
        self.assertNotIn("by gpt", self.prompts("opus"))
        self.assertNotIn("by opus", self.prompts("gpt"))
        audits = [(side, text) for role, side, text in self.requests if role.startswith("audit")]
        self.assertEqual(sorted(side for side, _ in audits), ["gpt", "opus"])
        self.assertIn("written by gpt", dict(audits)["opus"])  # each audited by the opposite family
        self.assertNotIn("written by gpt", dict(audits)["gpt"])
        # one kit, one case per content
        contents = [te._content(c) for c in (*kit.tiny, *kit.stress)]
        self.assertEqual(len(contents), len(set(contents)))
        self.assertEqual(len(kit.tiny), 3)
        self.assertEqual({c.name.split("-")[0] for c in kit.stress}, {"opus", "gpt"})
        # four sealed suites; the team folder shows none of them, and no verifier or generator
        store = run.suite_store
        frozen = [s for s in store.suites() if s["status"] == "frozen"]
        self.assertEqual({(s["track"], s["kind"]) for s in frozen},
                         {(f, k) for f in combined.VERIFIERS.values() for k in suites.SCORED_KINDS})
        text = "\n".join(p.read_text() for p in run.ctx.run_dir.rglob("*") if p.is_file())
        for name in [c["name"] for s in frozen for c in s["cases"]]:
            self.assertNotIn(name, text)
        self.assertNotIn("def verify", text)
        self.assertNotIn("def generate", text)
        self.assertFalse((run.ctx.run_dir / "a5_private").exists())
        # every shared input is on the exposure record: it can never be drawn as validation
        self.assertEqual(set(store.overlaps([*kit.tiny, *kit.stress])), {c.name for c in (*kit.tiny, *kit.stress)})
        asked = len(self.requests)
        self.assertEqual([c.name for c in te.prepare(self.team()).tiny], [c.name for c in kit.tiny])
        self.assertEqual(len(self.requests), asked)  # a resume only reads

    def test_a_conflicting_tiny_expectation_is_settled_by_the_solutions(self):
        self.tiny["gpt"] = self.tiny["gpt"].replace("if value > best:", "if value > best and len(subset) < 2:")
        run = self.team()
        kit = te.prepare(run)
        self.assertEqual([r["kept"]["objective"] for r in run.st["verifiers"]["resolved"]
                          if "greedy_trap" in r["case"]], [10.0])
        case = next(c for c in kit.tiny if "greedy_trap" in c.name)
        self.assertEqual((case.expected["feasible"], case.expected["objective"]), (True, 10.0))
        gpt = a5.load_kit(run.ctx.run_dir.parent / "verify-gpt")
        self.assertNotIn("a5_greedy_trap", [c.name for c in gpt.tiny])  # its refuted expectation is not used there

    def test_a_missing_verifier_is_a_verifier_defect_reported_as_such(self):
        self.down = {("a5", "gpt")}
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        self.assertIn("no verifier", te.defects(root)["gpt"])
        self.assertEqual(te.defects(root)["opus"], "")
        self.assertEqual(te.holds(root, self.problem), [])  # the published checker and one sound verifier decide
        self.assertEqual(len(te.holds(root, replace(self.problem, checker=None))), 1)
        self.assertTrue(run.kit.verifier)
        self.assertIn("gpt", run.st["verifiers"]["defects"])

    def test_a_missing_audit_holds_and_the_next_start_asks_again(self):
        self.down = {("audit", "opus"), ("audit", "gpt")}
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        self.assertTrue(all("audit" in why for why in te.defects(root).values()))
        self.assertEqual(len(te.holds(root, self.problem)), 2)
        self.down = set()
        te.prepare(self.team())
        self.assertEqual(te.holds(root, self.problem), [])

    def test_an_outage_of_a_session_is_told_apart_from_a_verifier_defect(self):
        run, respond = self.team(), self.respond

        def silent(role, messages, model):
            if SIDE[model] == "gpt" and role.startswith("a5"):
                raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)
            return respond(role, messages, model)

        llm.set_responder(silent)
        with mock.patch.object(llm.time, "sleep"):
            te.prepare(run)
        self.assertEqual(run.st["verifiers"]["out"], ["gpt"])
        llm.set_responder(respond)
        run = self.team()
        run.p = replace(run.p, checker=None)  # both are needed: the next start asks again
        te.prepare(run)
        self.assertEqual(run.st["verifiers"]["out"], [])

    def test_a_restart_counts_the_calls_of_the_sessions_and_of_a6(self):
        """Both sessions and A6 ran, but no state.json saved their calls (a kill)."""
        run = self.team()
        te.prepare(run)
        te.training_cases(run)
        used = dict(run.ctx.budget.used)
        self.assertGreater(min(used["a5"], used["audit"], used["a6"]), 0)
        again = self.team()
        for name in combined.VERIFIERS.values():
            state = again.ctx.run_dir.parent / name / coordinator.STATE
            state.write_text(json.dumps(json.loads(state.read_text()) | {"calls_used": {}}))
        tasks.Cast(again.ctx.settings, again.ctx.run_dir).resume(again.ctx.budget)
        self.assertEqual(again.ctx.budget.used, used | {"a2": 0})
        sessions = [te._session(again, side).ctx.budget.used for side in config.SIDES]
        self.assertEqual(sum(s["a5"] for s in sessions), used["a5"])

    def test_without_an_evaluator_folder_private_files_stay_in_the_run_folder(self):
        ctx = make_ctx(self.respond, tmp=self.tmp / "track")
        self.assertEqual((ctx.private_root, ctx.kit_runs), (ctx.run_dir, ()))
        coordinator._Run(self.problem, ctx).set_kit(Kit(invariants=["I"], verifier="", tiny=[], stress=[]))
        self.assertTrue((ctx.run_dir / coordinator.KIT).is_file())
        self.assertEqual(coordinator._Run(self.problem, ctx).kit.invariants, ["I"])

    def test_the_team_context_must_be_private(self):
        run = self.team()
        run.ctx = replace(run.ctx, evaluator=None)
        with self.assertRaises(ValueError):
            te.prepare(run)


class SettledTests(Base):
    def opinion(self, objective, chosen):
        path = self.tmp / "own" / f"answer-{objective}-{len(chosen)}.json"
        path.write_text(json.dumps({"objective_value": objective, "chosen": chosen}))
        return {"feasible": True, "objective": objective, "solution": str(path)}

    def test_only_a_judged_solution_settles_a_conflict(self):
        run, case = self.team(), self.witnessed("t")
        right, wrong = self.opinion(7.0, [1]), self.opinion(14.0, [1, 2])
        self.assertEqual(te._settled(run, case.path, [right, wrong])[0]["objective"], 7.0)
        infeasible = {"feasible": False, "objective": None}
        self.assertEqual(te._settled(run, case.path, [infeasible, wrong]), (None, True))  # excluded and reported
        unknown = {"feasible": None, "objective": None}
        self.assertEqual(te._settled(run, case.path, [unknown, right]), (right, False))


class NoCheckerTests(Base):
    checker = False

    def test_both_verifiers_judge_and_a_defective_one_holds(self):
        run = self.team()
        kit = te.prepare(run)
        root = run.ctx.run_dir.parent
        self.assertEqual(te.holds(root, self.problem), [])
        self.assertTrue(kit.stress and all(c.expected["feasible"] for c in kit.stress))
        required = te.Required(run.ctx.run_dir)
        out = te.block(run, required, [self.witnessed("good"), self.witnessed("bad", chosen=(1, 2))], "test")
        self.assertEqual((out["added"], [h["case"] for h in out["held"]]), (["good"], ["bad"]))
        self.assertIn("rejected", out["held"][0]["why"])
        # one verifier now misreads the statement: its self-test does not answer for it, and nothing is decided
        folder = root / "verify-gpt"
        changed = replace(a5.load_kit(folder), verifier=STRICT_VERIFIER)
        (folder / "a5_private" / "kit.json").write_text(json.dumps(changed.to_dict()))
        self.assertIn("not self-tested", te.holds(root, self.problem)[0])
        out = te.block(run, required, [self.witnessed("exact", capacity=6)], "test")
        self.assertEqual((out["added"], required.version), ([], 1))
        self.assertIn("no verdict", out["held"][0]["why"])
        found = te.recheck(run, required, {"candidate": Candidate(solver=GREEDY, origin="A2")})["candidate"]
        self.assertEqual((found["complete"], found["failed"], found["unmeasured"]), (False, {}, ["good"]))

    def test_a_case_both_verifiers_accept_counts_as_a_pass(self):
        run = self.team()
        te.prepare(run)
        required = te.Required(run.ctx.run_dir)
        other = replace(self.row(self.witnessed("elsewhere", 12)), checked=False)
        self.assertTrue(required.passed("any", Report([other])))  # nothing is required yet
        te.block(run, required, [self.witnessed("good")], "test")
        case, = required.cases
        for count in (0, 1):
            for status in (OK, INFEASIBLE):
                row = replace(self.row(case, status), checked=False, verifier_count=count)
                self.assertFalse(required.passed("unconfirmed", Report([row])))
                self.assertEqual(required.failed("unconfirmed"), {})
        solvers = {"sound": Candidate(solver=GREEDY, origin="A2"), "overfull": Candidate(solver=OVERFILL, origin="A2")}
        found = te.recheck(run, required, solvers)
        self.assertEqual((found["sound"]["complete"], found["sound"]["unmeasured"]), (True, []))
        self.assertEqual((found["overfull"]["complete"], list(found["overfull"]["failed"])), (False, ["good"]))

    def test_a_verifier_no_settled_case_tested_is_a_defect(self):
        echoes = GOOD_VERIFIER.replace('"objective": value,', '"objective": solution["objective_value"],')
        self.assertNotEqual(echoes, GOOD_VERIFIER)
        self.verifier = {side: f"{echoes}\n# {side}\n" for side in SIDE.values()}
        self.tiny = dict.fromkeys(SIDE.values(), CRASHING_TINY)
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        for why in te.defects(root).values():
            self.assertIn("no settled tiny case of either kit", why)
        self.assertEqual(len(te.holds(root, self.problem)), 2)

    def test_a_resume_draws_missing_tiny_cases_again_and_nothing_else(self):
        good, self.tiny = self.tiny, dict.fromkeys(SIDE.values(), CRASHING_TINY)
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        for tiny, held in ((self.tiny, 2), (good, 0)):
            self.tiny, self.requests = tiny, []
            te.prepare(self.team())
            self.assertEqual({role for role, _side, _text in self.requests}, {"a5:tiny"})
            self.assertEqual(len(te.holds(root, self.problem)), held)
        self.requests = []
        te.prepare(self.team())
        self.assertEqual(self.requests, [])

    def test_a_redraw_without_calls_left_leaves_the_hold(self):
        self.tiny = dict.fromkeys(SIDE.values(), CRASHING_TINY)
        with mock.patch.object(a5, "redraw_tiny", side_effect=BudgetExceeded("a5")):
            run = self.team()
            te.prepare(run)
        self.assertEqual(len(te.holds(run.ctx.run_dir.parent, self.problem)), 2)

    def test_a_verifier_without_cases_of_its_own_is_tested_on_the_other_kits(self):
        self.tiny["gpt"] = CRASHING_TINY
        run = self.team()
        te.prepare(run)
        self.assertEqual(te.holds(run.ctx.run_dir.parent, self.problem), [])
        self.verifier["gpt"] = STRICT_VERIFIER
        run = self.team("R2")
        te.prepare(run)
        self.assertIn("enumerated optimum", te.defects(run.ctx.run_dir.parent)["gpt"])

    def test_a_replay_outside_the_run_needs_a_sound_pair(self):
        first = self.team()
        te.prepare(first)
        root, settings = first.ctx.run_dir.parent, first.ctx.settings

        def judges():
            judge = recompute.latest(settings, self.problem, first.ctx.python)
            return {r.parent.name for r in judge.runs}, judge.required

        self.assertEqual(judges(), ({"R1"}, 2))
        shutil.copytree(root / "verify-opus", root.parent / "R2" / "verify-opus")  # a newer run that stopped early
        os.utime(root.parent / "R2" / "verify-opus" / "a5_private" / "kit.json", (2e9, 2e9))
        self.assertEqual(judges(), ({"R1"}, 2))
        shutil.rmtree(root.parent / "R2")
        (root / "verify-gpt" / te.SELF_TEST).unlink()  # two verifiers, one defective: no run has a sound pair
        self.assertEqual(judges(), (set(), 2))
        case = self.witnessed("any")
        judge = recompute.latest(settings, self.problem, first.ctx.python)
        found = judge(case.path, Path(case.expected["witness"]), 7.0)
        self.assertEqual(found["status"], CHECKER_ERROR)
        published = toy_problem()
        self.assertEqual(recompute.latest(settings, published, first.ctx.python), published.checker)

    def test_the_self_test_names_the_defective_verifier(self):
        self.verifier["gpt"] = STRICT_VERIFIER
        run = self.team()
        te.prepare(run)
        root = run.ctx.run_dir.parent
        self.assertEqual(te.defects(root)["opus"], "")
        self.assertTrue(te.defects(root)["gpt"])
        self.assertEqual(len(te.holds(root, self.problem)), 1)


class RequiredTests(Base):
    def setUp(self):
        super().setUp()
        self.team_run = self.team()
        self.team_run.set_kit(Kit(invariants=[], verifier="", tiny=[], stress=[]))
        self.required = te.Required(self.team_run.ctx.run_dir)

    def proven(self, *args, **kw) -> Case:
        found, why = te.verified(self.team_run, self.witnessed(*args, **kw))
        self.assertEqual(why, "")
        return found

    def test_a_late_case_makes_every_earlier_pass_incomplete(self):
        first, late = self.proven("first"), self.proven("late", 11)
        self.required.add([first], "seed")
        for sha in ("candidate", "control"):
            self.assertTrue(self.required.passed(sha, Report([self.row(first)])))
        before = self.required.digest
        self.assertEqual(self.required.add([late], "A6"), 2)
        self.assertNotEqual(self.required.digest, before)
        for sha in ("candidate", "control"):
            self.assertFalse(self.required.complete(sha))
            self.assertEqual([c.name for c in self.required.missing(sha)], ["late"])
        self.assertTrue(self.required.passed("candidate", Report([self.row(late)])))
        self.assertFalse(self.required.complete("control"))
        self.assertTrue(te.Required(self.team_run.ctx.run_dir).complete("candidate"))  # a resume reads the same list

    def test_recheck_runs_the_candidate_and_the_control_on_what_is_missing(self):
        te.block(self.team_run, self.required, [self.witnessed("first")], "seed")
        solvers = {"candidate": Candidate(solver=GREEDY, origin="A2"),
                   "control": Candidate(solver=OVERFILL, origin="A2")}
        out = te.recheck(self.team_run, self.required, solvers)
        self.assertTrue(out["candidate"]["complete"])
        self.assertEqual((out["control"]["complete"], list(out["control"]["failed"])), (False, ["first"]))
        te.block(self.team_run, self.required, [self.witnessed("late", 11)], "A6")
        with mock.patch.object(self.team_run, "evaluate", wraps=self.team_run.evaluate) as ran:
            out = te.recheck(self.team_run, self.required, solvers)
        self.assertEqual([[c.name for c in call.args[1]] for call in ran.call_args_list], [["late"], ["late"]])
        self.assertEqual((out["candidate"]["version"], out["candidate"]["complete"]), (2, True))

    def test_a_checker_crash_is_neither_a_pass_nor_a_failure(self):
        case = self.proven("one")
        self.required.add([case], "seed")
        lost = self.row(case, CHECKER_ERROR)
        self.assertFalse(self.required.passed("s", Report([lost])))
        self.assertEqual(self.required.failed("s"), {})
        with mock.patch.object(self.team_run, "evaluate", return_value=Report([lost])) as ran:
            out = te.recheck(self.team_run, self.required, {"s": Candidate(solver=GREEDY, origin="A2")})["s"]
        self.assertEqual(ran.call_count, te.TRIES)  # bounded, then it waits
        self.assertEqual((out["complete"], out["failed"], out["unmeasured"]), (False, {}, ["one"]))
        self.assertEqual(te.triage(self.team_run, [case], Report([lost]))["unmeasured"], [case])

    def test_one_timeout_is_measured_again_and_the_second_run_decides(self):
        cases = [self.proven(f"c{k}", 10 + k) for k in range(4)]
        self.required.add(cases, "seed")
        solver = {"s": Candidate(solver=GREEDY, origin="A2")}

        def runs(*late):
            """Each run's rows: the cases of `late[k]` time out in run k."""
            left = list(late)

            def evaluate(cand, todo, label, **kw):
                slow = left.pop(0)
                return Report([self.row(c, TIMEOUT if c.name in slow else OK) for c in todo])
            return mock.patch.object(self.team_run, "evaluate", side_effect=evaluate)

        with runs({"c1"}, set()) as ran:  # the machine was busy
            self.assertTrue(te.recheck(self.team_run, self.required, solver)["s"]["complete"])
        self.assertEqual([[c.name for c in call.args[1]] for call in ran.call_args_list],
                         [["c0", "c1", "c2", "c3"], ["c1"]])
        other = {"t": Candidate(solver=GREEDY + "\n# other", origin="A2")}
        with runs({"c1"}, {"c1"}):  # the solver is slow
            self.assertEqual(te.recheck(self.team_run, self.required, other)["t"]["failed"], {"c1": TIMEOUT})
        third = {"u": Candidate(solver=GREEDY + "\n# third", origin="A2")}
        with runs({"c0", "c1", "c2"}) as ran:  # too many to be chance: not run again
            self.assertEqual(len(te.recheck(self.team_run, self.required, third)["u"]["failed"]), 3)
        self.assertEqual(ran.call_count, 1)

    def test_a_confirmed_failure_stays_and_limits_count(self):
        case = self.proven("one", limit=5)
        self.required.add([case], "seed")
        self.required.passed("long", Report([self.row(case, limit=50)]))
        self.assertFalse(self.required.complete("long"))  # a pass under a longer limit shows nothing
        self.required.passed("s", Report([self.row(case, INFEASIBLE)]))
        self.assertFalse(self.required.passed("s", Report([self.row(case)])))
        self.assertEqual(list(self.required.failed("s")), ["one"])
        self.assertTrue(self.required.passed("ok", Report([self.row(case)])))
        self.assertEqual(self.required.add([replace(case, time_limit=2)], "stricter"), 2)
        self.assertFalse(self.required.complete("ok"))

    def test_identical_inputs_under_other_names_are_one_case(self):
        a, b = self.proven("a"), self.proven("b")
        self.assertEqual(self.required.add([a, b], "both"), 1)
        self.assertEqual([c.name for c in self.required.cases], ["a"])
        self.assertEqual(self.required.add([b], "again"), 1)
        self.assertTrue(self.required.passed("s", Report([self.row(b)])))
        renamed = replace(a, name="x")
        self.assertTrue(self.required.passed("t", Report([self.row(renamed)]), [renamed]))

    def test_an_explicit_batch_must_identify_the_input_unambiguously(self):
        first, other = self.proven("first"), self.proven("other", 11)
        self.required.add([first], "seed")
        report = Report([self.row(first)])
        self.assertFalse(self.required.passed("s", report, [other]))
        self.assertFalse(self.required.passed("s", report, [replace(other, name=first.name), first]))

    def test_unverified_private_scored_and_foreign_cases_are_refused(self):
        proven = self.proven("a")
        foreign = dict(proven.expected["verified"], key={"spec": "other", "checker": None, "direction": "maximize"})
        private = self.tmp / "a5_private" / "a.json"
        private.parent.mkdir()
        shutil.copyfile(proven.path, private)
        self.required.add([proven], "seed")
        for case in (self.witnessed("b", 12), replace(proven, kind="validation"), replace(proven, path=str(private)),
                     replace(proven, expected=proven.expected | {"verified": foreign})):
            with self.assertRaises(ValueError):
                self.required.add([case], "no")
        self.assertEqual(self.required.version, 1)
        out = te.block(self.team_run, self.required, [self.witnessed("over", chosen=(1, 2))], "bad witness")
        self.assertEqual((out["added"], out["version"]), ([], 1))
        self.assertIn("rejected", out["held"][0]["why"])

    def test_a_damaged_or_lost_list_is_refused(self):
        case = self.proven("a")
        self.required.add([case], "seed")
        good = self.required.path.read_text()
        for bad in (good[:-20], good.replace('"version": 1', '"version": 3'), "{}"):
            self.required.path.write_text(bad)
            with self.assertRaises(te.Damaged):
                self.required.missing("s")
            with self.assertRaises(te.Damaged):
                self.required.add([case], "over it")
        self.required.path.unlink()
        with self.assertRaises(te.Damaged):
            self.required.complete("s")
        self.required.path.write_text(good)
        Path(case.path).write_text("{}")
        with self.assertRaises(te.Damaged):
            self.required.missing("s")

    def test_concurrent_adds_lose_nothing(self):
        cases = [self.proven(f"c{k}", 10 + k) for k in range(8)]
        threads = [threading.Thread(target=te.Required(self.required.path.parent).add, args=([c], c.name))
                   for c in cases]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)
        self.assertEqual(self.required.version, len(cases))
        self.assertEqual({c.name for c in self.required.cases}, {c.name for c in cases})

    def test_known_regressions_join_once_by_content(self):
        a, b, unknown = self.witnessed("a"), self.witnessed("b"), replace(self.witnessed("u", 13), expected=None)
        self.team_run.set_kit(replace(self.team_run.kit, regression=[a, b, unknown]))
        out = te.reconcile(self.team_run, self.required)
        self.assertEqual((out["version"], len(self.required.cases), out["problems"]), (1, 1, []))
        self.assertEqual(te.reconcile(self.team_run, self.required)["version"], 1)
        self.assertEqual(len(self.required.kit().regression), 1)

    def test_triage_never_makes_a_quality_gap_a_blocker(self):
        block, gap, private = self.witnessed("f"), self.witnessed("g", 11), self.witnessed("p", 12, kind=STRESS)
        report = Report([self.row(block, CRASH), self.row(gap, objective=1.0), self.row(private, INFEASIBLE)])
        out = te.triage(self.team_run, [block, gap, private], report)
        self.assertEqual({k: [c.name for c in v] for k, v in out.items()},
                         {"block": ["f"], "training": ["g"], "disclose": ["p"], "unmeasured": []})


class ProbeTests(Base):
    def setUp(self):
        super().setUp()
        self.team_run = self.team()
        self.team_run.set_kit(Kit(invariants=[], verifier="", tiny=[], stress=[]))
        self.required = te.Required(self.team_run.ctx.run_dir)

    def test_two_generators_one_plan_and_a_defeat_blocks_every_solver_until_rechecked(self):
        run, baseline = self.team_run, Candidate(solver=FRAGILE, origin="A2")
        out = te.probe(run, {"baseline": baseline}, required=self.required)
        self.assertTrue(run.st["a6"]["opus"]["cases"] and run.st["a6"]["gpt"]["cases"], run.st["a6"])
        self.assertEqual(out["incomplete"], [])
        self.assertTrue(out["blocked"], out)
        self.assertEqual(out["version"], self.required.version)
        self.assertEqual(len(self.required.cases), len(out["blocked"]))
        found = te.recheck(run, self.required, {"baseline": baseline, "control": Candidate(solver=GREEDY, origin="A2")})
        self.assertTrue(found["baseline"]["failed"])
        self.assertTrue(found["control"]["complete"], found)
        # the second generator is told features, never the first's code
        second = [t for role, side, t in self.requests if side == "gpt"]
        self.assertTrue(any("cover these first" in t for t in second))
        self.assertFalse(any("by opus" in t for t in second))
        plan = json.loads((run.ctx.run_dir / te.PLAN).read_text())
        self.assertTrue({"size:low", "size:high", "symmetry", "misleading"} <= {c["id"] for c in plan["cells"]})
        # a training input can never be drawn as validation; the same bytes are not probed twice
        train = te._train(run)
        self.assertEqual(set(run.suite_store.overlaps(train)), {c.name for c in train})
        asked = len(self.requests)
        again = te.probe(run, {"baseline": baseline}, required=self.required)
        self.assertEqual((again["blocked"], len(self.requests)), ([], asked))

    def sampled(self) -> tuple[coordinator._Run, Candidate]:
        """A team whose loop keeps one defeat of its ladder's six, and a solver that crashes on every input."""
        run = self.team(adversary=QUICK | {"rounds": 0, "keep": 1})
        run.set_kit(Kit(invariants=[], verifier="", tiny=[], stress=[]))
        te.training_cases(run)
        return run, Candidate(solver=FRAGILE.replace("150", "0"), origin="A2")

    def test_every_feasibility_failure_blocks_although_training_keeps_a_sample(self):
        run, cand = self.sampled()
        result = te._challenge(run, cand, "opus", 600.0)
        self.assertEqual((len(result["rows"]), len(result["train"])), (6, 1))
        out = te._absorb(run, self.required, cand, "opus", result)
        self.assertEqual((len(out["blocked"]), out["held"]), (6, []))
        self.assertEqual(len(self.required.cases), 6)
        self.assertEqual(len([c for c in te._train(run) if (c.expected or {}).get("defeat")]), 1)

    def test_advisory_policy_covers_unsampled_legacy_a6_probes_and_remeasurement(self):
        run = self.team_run
        run.ctx.settings.extra["sections"]["combined"].update(enabled=True, extremes="advisory")
        first = self.witnessed("unmarked", kind=TRAIN)
        second = self.witnessed("unmeasured", capacity=11, kind=TRAIN)
        probe = replace(first, expected=first.expected | {"class": "infeasible"})
        data = {"train": [], "unsampled": [probe, second], "twins": []}
        with mock.patch.object(te, "_join_train"), mock.patch.object(
                te, "measured", return_value=Report([self.row(second, INFEASIBLE)])):
            out = te._absorb(run, self.required, Candidate(GREEDY, "A2"), "opus", data)
        self.assertEqual(out["blocked"], [])
        self.assertCountEqual(out["advisory"], ["unmarked", "unmeasured"])
        self.assertFalse(self.required.cases)
        self.assertTrue(all(c.expected["advisory"] for c in run.kit.regression))

    def test_a_lost_measurement_outside_the_sample_is_taken_again(self):
        run, cand = self.sampled()
        with mock.patch.object(a6, "_slept", return_value=900.0):  # these outcomes say nothing about the solver
            result = te._challenge(run, cand, "opus", 600.0)
        self.assertEqual((result["train"], {c.expected["class"] for c in result["unsampled"]}), ([], {None}))
        out = te._absorb(run, self.required, cand, "opus", result)
        self.assertEqual((len(out["blocked"]), out["held"]), (6, []))

    def test_an_adversarial_input_is_on_the_exposure_record_before_a_solver_runs_on_it(self):
        run, solver = self.team_run, Candidate(solver=GREEDY, origin="A2")
        te.training_cases(run)
        seen = []

        def killed(source, cases, **kw):
            seen.extend(cases)
            raise KeyboardInterrupt  # the process ends while the batch runs

        with mock.patch.object(a6.engine, "evaluate", side_effect=killed), self.assertRaises(KeyboardInterrupt):
            te._challenge(run, solver, "opus", 600.0)
        self.assertTrue(seen)
        self.assertEqual(set(run.suite_store.overlaps(seen)), {c.name for c in seen})

    def test_a_checker_crash_in_a_probe_is_held_and_never_blocks(self):
        case = self.witnessed("adv-train-1", kind=TRAIN)
        lost = replace(case, expected=case.expected | {"defeat": "failed", "class": "checker_error"})
        result = {"train": [lost], "twins": [], "validation": [], "rows": [{}], "generator": "", "minutes": 0.1,
                  "calls": 0, "notes": []}
        with mock.patch.object(self.team_run, "evaluate", return_value=Report([self.row(lost, CHECKER_ERROR)])):
            out = te._absorb(self.team_run, self.required, Candidate(solver=GREEDY, origin="A2"), "opus", result)
        self.assertEqual((out["blocked"], [h["case"] for h in out["held"]]), ([], ["adv-train-1"]))
        self.assertEqual(self.required.version, 0)
        self.assertEqual(self.team_run.block_defeats(), [])

    def test_a_passed_deadline_or_an_outage_is_incomplete_evidence(self):
        self.down = {("a6", "gpt"), ("generator", "gpt")}
        out = te.probe(self.team_run, {"b": Candidate(solver=GREEDY, origin="A2")}, required=self.required, until=1.0)
        self.assertEqual({(i["solver"], i["side"]) for i in out["incomplete"]}, {("b", "opus"), ("b", "gpt")})
        self.assertEqual((out["blocked"], self.team_run.st["a6"]["gpt"]["cases"]), ([], 0))
        self.assertTrue(self.team_run.st["a6"]["opus"]["cases"])


if __name__ == "__main__":
    unittest.main()
