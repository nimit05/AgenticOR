"""A combined run from launch to its released solver (docs/COMBINED.md, "Launch, final step and round scheduling"),
offline: the paired harness with one team folder and two verifier folders. The team is the ordinary coordinator with
the opus side's models, standing in for fora.team; it keeps no change ledger, so what fora.changes establishes from one
is faked (tests/test_changes.py covers it)."""

import json
import sys
import time
import types
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import (changes, combined, config, coordinator, engine, llm, paired, preflight, recompute, registry,
                  submission, tasks, team_evidence, tracks)
from fora import release as releases
from fora import round as rounds
from fora.agents import a2_programmer as a2
from fora.types import ADV_VALIDATION, PASS, VALIDATION, Budget, Candidate, Context
from tests.support import algo_python, toy_problem
from tests.test_paired import ASTRA, NAMES, OPUS, Paired, approval, responder, tagged
from tests.test_paired_archived import archive

TEAM, (VO, VG) = combined.TEAM, combined.VERIFIERS.values()


class Combined(Paired):
    """Paired in the combined mode. `held` names the candidates (TAG prefix) that may not displace the incumbent."""

    def __init__(self, test, *, sets=None):
        super().__init__(test, sets=["combined.enabled=true", *(sets or [])])
        self.held: str | None = None
        for name, fake in (("displaces", lambda *args: self.displaces(*args)), ("nominee_reasons", lambda *args: []),
                           ("team_coverage", lambda team, sha, pin: changes.Coverage(
                               sha, registry.INDEPENDENT, ("claude",), (OPUS,), (), (), {}))):
            patcher = mock.patch.object(changes, name, fake)
            patcher.start()
            test.addCleanup(patcher.stop)
        self.asked: list = []

    def displaces(self, settings, key, status, incumbent):
        self.asked.append((status, incumbent))
        return "reviewed by its own family only" if self.held and status in self.held_shas() else None

    def held_shas(self) -> set:
        nominees = (self.state(TEAM).get("paired") or {}).get("nominees") or []
        return {n["sha256"] for n in nominees if n["line"] == self.held}

    def team_ctx(self):
        """A worker context of the team whose every call belongs to a job of the opus side."""
        ctx = self.ctx(TEAM)
        ctx.settings.models_by_role = {**ctx.settings.models_by_role,
                                       **config.paired_models(ctx.settings.paired, "opus-author")}
        return ctx

    def verifier(self, name: str, audit: dict | None) -> None:
        """What a verifier session leaves: its kit, its frozen suites and the audit of its tests."""
        ctx = self.ctx(name)
        run = coordinator._Run(self.problem, ctx)
        ctx.save("a5_private/kit.json", self.kit.to_dict())
        for kind in (VALIDATION, ADV_VALIDATION):
            cases, info = self.draw_suite(self.problem, self.kit, ctx, kind, draw=0)
            run.freeze_suite(kind, cases, info, purpose="frozen before search")
        ctx.save("a5_private/self-test.json", {"verifier": recompute.Verifier(ctx.run_dir, self.kit).digest,
                                              "failed": []})
        run.st["paired"] = {"audit": audit}
        run.save()

    def prepare_run(self) -> None:
        self.pin, self.budget = paired.prepare(self.base, self.problem, self.run_dir, python=algo_python(),
                                               log=lambda m: None)

    def run(self, *, audits=None, improve=True, edit=None) -> dict:
        self.prepare_run()
        for name in (VO, VG):
            self.verifier(name, (audits or {}).get(name, {"decision": PASS, "confirmed": 0}))
        coordinator._Run(self.problem, self.team_ctx()).baseline_phase()
        if improve:
            coordinator._Run(self.problem, self.team_ctx()).improve_phase()
        if improve:  # this harness uses the ordinary coordinator in place of the team's close_track
            state = self.state(TEAM)
            state["paired"]["required_digest"] = team_evidence.Required(self.run_dir / TEAM).digest
            coordinator.save_state(self.run_dir / TEAM, state)
        if edit:
            state = self.state(TEAM)
            edit(state)
            coordinator.save_state(self.run_dir / TEAM, state)
        return self.finalize()

    def finalize(self) -> dict:
        return paired.finalize(self.problem, self.run_dir, python=algo_python(), sets=self.sets, log=lambda m: None,
                               root=self.tmp)

    def view(self) -> dict:
        return registry.view(self.base, registry.key_of(self.problem, self.base))

    def seed_record(self, tag: str, *, tier: str | None = None) -> str:
        """A solver another run recorded, and designated when `tier` is given."""
        key, text = registry.key_of(self.problem, self.base), engine.compose(tagged(tag), None)
        sha = releases.sha256(text)
        registry.save_record(self.base, key, text.encode(), info={"origin": "A2", "candidate": tag, "run": "old/run"})
        if tier:
            registry.set_fallback(self.base, key, sha, tier=tier, why="another run")
        return sha


def on(**values):
    return config.load(overrides={"combined": {"enabled": True}, **values})


class LaunchTests(unittest.TestCase):
    def test_one_team_and_its_verifiers_take_the_place_of_the_tracks(self):
        self.assertEqual(paired.track_names(on()), [TEAM])
        self.assertEqual(paired.track_names(config.load()), list(NAMES))
        self.assertEqual(list(paired.kit_sources(Path("/r"), on())), [VO, VG])
        self.assertEqual(paired.kit_sources(Path("/r"), config.load()), {n: Path("/r") / n for n in NAMES})

    def test_the_judge_without_a_checker_needs_both_verifiers(self):
        run = Path("/r")
        both = (run / VO, run / VG)
        self.assertEqual(paired.kit_runs(run, [TEAM]), both)
        self.assertEqual(paired.kit_runs(run, {VO: None, VG: None}), both)  # a missing kit is still required
        self.assertEqual(paired.kit_runs(run, NAMES), tuple(run / n for n in NAMES))
        h = Combined(self)
        h.prepare_run()
        judge = recompute.checker_for(replace(h.problem, checker=None),
                                      replace(h.ctx(TEAM), kit_runs=paired.kit_runs(h.run_dir, [TEAM])))
        self.assertEqual(judge.required, 2)
        h.verifier(VO, None)
        h.verifier(VG, None)  # the same verifier twice is one opinion
        solution = h.tmp / "s.json"
        solution.write_text("{}")
        found = judge(h.problem.public[0].path, solution, 1.0)
        self.assertEqual(found["status"], "checker_error")
        self.assertIn("1 of 2", found["message"])

    def test_the_final_step_and_the_team_worker_judge_with_the_verifier_folders(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        seen = []
        init = coordinator._Run.__init__
        with mock.patch.object(coordinator._Run, "__init__", autospec=True,
                               side_effect=lambda run, p, ctx, *a, **k: seen.append(ctx) or init(run, p, ctx, *a, **k)):
            h.run()
        final = [c for c in seen if c.run_dir.name == paired.FINAL]
        self.assertTrue(final)
        for ctx in final:
            self.assertEqual(ctx.kit_runs, combined.kit_folders(h.run_dir))
        sets = [*h.sets, *paired.track_sets(TEAM, h.run_dir, h.budget)]
        with mock.patch.object(config.Settings, "runs_dir", h.tmp / "runs"), \
                mock.patch.object(coordinator.problem_loader, "load", return_value=h.problem), \
                mock.patch.object(coordinator, "problem_dir", return_value=h.tmp):
            _, ctx = coordinator.build_context("toyknap", "baseline", run_id=f"R1/{TEAM}", python=algo_python(),
                                               sets=sets)
        self.assertEqual(ctx.kit_runs, combined.kit_folders(h.run_dir))

    def test_no_role_of_the_team_has_a_model_outside_a_job(self):
        h = Combined(self)
        h.prepare_run()
        team = h.ctx(TEAM).settings
        for role in (*config.AUTHOR_ROLES, "a5", "audit"):
            with self.assertRaises(config.Unassigned):
                team.models(role)
        for name, a5, auditor in ((VO, OPUS, ASTRA), (VG, ASTRA, OPUS)):
            found = h.ctx(name).settings
            self.assertEqual((found.models("a5"), found.models("audit")), ([a5], [auditor]))
            with self.assertRaises(config.Unassigned):
                found.models("a2")

    def test_the_team_module_runs_the_phases_of_the_team_folder_only(self):
        h = Combined(self)
        h.prepare_run()
        team = types.ModuleType("fora.team")
        team.Team = type("Team", (coordinator._Run,), {})
        with mock.patch.dict(sys.modules, {"fora.team": team}), mock.patch("fora.team", team, create=True):
            self.assertIsInstance(coordinator.runner_of(h.problem, h.ctx(TEAM)), team.Team)
            self.assertNotIsInstance(coordinator.runner_of(h.problem, h.ctx(VO)), team.Team)

    def test_the_two_modes_declare_the_same_calls_and_minutes(self):
        for share in (1.0, 0.75, 0.35):
            with self.subTest(calls_per_track=share):
                budgets = {}
                for kind in (Paired, Combined):
                    h = kind(self, sets=[f"paired.calls_per_track={share}"])
                    h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(),
                                                     log=lambda m: None)
                    budgets[kind] = h.budget
                    if kind is Combined:  # the worker already holds the scaled numbers: never scaled twice
                        self.assertEqual(h.ctx(TEAM).settings.budget["calls"], tasks.ceilings(h.base))
                totals = [{role: sum(t["calls"][role] for t in b["tracks"].values()) for role in
                           next(iter(b["tracks"].values()))["calls"]} for b in budgets.values()]
                a2 = [t.pop("a2") for t in totals]
                self.assertEqual(totals[0], totals[1])
                self.assertEqual(a2[1], combined.policy(on()).a2_calls)
                self.assertEqual(budgets[Paired]["compute_minutes"], budgets[Combined]["compute_minutes"])

    def test_the_protocols_of_the_two_modes_differ_only_by_the_mode(self):
        def flat(value, path=""):
            if not isinstance(value, dict):
                return {path: value}
            return {k: v for key, item in value.items() for k, v in flat(item, f"{path}.{key}".strip(".")).items()}

        found = [flat(paired.resolved_protocol(s, toy_problem(), code={})) for s in (config.load(), on())]
        self.assertEqual({k for k in {**found[0], **found[1]} if found[0].get(k, "-") != found[1].get(k, "-")},
                         {"configuration.combined.enabled", "review.experiment",
                          "review.tracks.opus-author", "review.tracks.gpt-author"})


class FinalStepTests(unittest.TestCase):
    def test_the_best_of_one_portfolio_is_released_on_both_verifiers_suites(self):
        h = Combined(self)
        inc = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "team-m1-h": 12.0}
        record = h.run()
        self.assertEqual(record["experiment"]["mode"], "combined")
        self.assertEqual(sorted(s["name"] for s in record["shortlist"]), ["T/fresh", "T/incumbent"])
        self.assertEqual({(s["track"], s["kind"], s["source"]) for s in record["evidence"]["suites"]},
                         {(n, k, "frozen before search") for n in (VO, VG) for k in (VALIDATION, ADV_VALIDATION)})
        self.assertEqual(record["decision"]["released"], "T/fresh")
        self.assertEqual(h.view()["incumbent"], record["decision"]["sha256"])
        self.assertEqual([i for _, i in h.asked], [inc, inc])
        approval = json.loads(next((h.run_dir / "final" / "reviews").glob("C5A-*.binding.json")).read_text())
        self.assertEqual((approval["author_models_used"], approval["reviewer_models_used"]), ([OPUS], [ASTRA]))
        store = coordinator._Run(h.problem, h.ctx(VO)).suite_store
        for name in (VO, VG):  # one comparison per suite
            self.assertIsNone(store.available(VALIDATION, run=f"toyknap/R1/{name}", track=name))

    def test_an_inconclusive_result_keeps_the_incumbent(self):
        h = Combined(self)
        inc = h.seed_incumbent("inc")
        record = h.run()  # every solver scores the same
        self.assertEqual((record["decision"]["released"], record["decision"]["outcome"]), (None, "keep"))
        self.assertEqual(h.view()["incumbent"], inc)

    def test_without_an_incumbent_the_strongest_passing_solver_is_adopted_without_a_gain(self):
        h = Combined(self)
        h.values = {"team-m1-h": 12.0}
        record = h.run()
        self.assertEqual((record["decision"]["released"], record["outcome"]["outcome"]), ("T/fresh", "first"))
        self.assertEqual({i for _, i in h.asked}, {None})  # nothing to displace; a strict review rule still counts

    def test_a_c5_failure_never_promotes_the_second_best(self):
        h = Combined(self, sets=['combined.extremes="block"'])
        inc = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "team-m1-h": 12.0}
        h.blocked = {"team-m1-h": {f"final{a}-k0" for a in range(5)}}
        record = h.run()
        self.assertEqual(record["outcome"]["winner"], "T/fresh")
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(h.view()["incumbent"], inc)

    def test_a_candidate_that_may_not_displace_the_incumbent_is_measured_but_never_wins(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "team-m1-h": 12.0}
        h.held = "fresh"
        record = h.run()
        self.assertEqual([s["name"] for s in record["shortlist"]], ["T/incumbent"])
        self.assertNotIn("T/fresh", record["contenders"])
        apart, = record["apart"]
        self.assertEqual((apart["name"], apart["apart"]), ("T/fresh", "reviewed by its own family only"))
        self.assertFalse(apart["measured"]["competing"])
        self.assertGreater(apart["measured"]["against_incumbent"]["gain"]["V"], 0)
        self.assertEqual(record["decision"]["released"], "T/incumbent")

    def test_a_status_that_cannot_be_judged_does_not_compete(self):
        h = Combined(self)
        inc = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "team-m1-h": 12.0}
        h.displaces = mock.Mock(side_effect=RuntimeError("ledger damaged"))
        record = h.run()
        self.assertEqual(record["shortlist"], [])
        self.assertTrue(all("ledger damaged" in a["apart"] for a in record["apart"]))
        self.assertEqual(h.view()["incumbent"], inc)

    def test_the_portfolio_is_capped_and_each_solver_enters_once(self):
        h = Combined(self, sets=["combined.nominees=1"])
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "team-m1-h": 12.0}

        def twice(state):
            state["paired"]["nominees"] *= 2
        record = h.run(edit=twice)
        self.assertEqual(len(record["shortlist"]), 1)
        self.assertEqual(len(record["duplicates"]), 2)
        self.assertTrue(any("nominee limit" in why for x in record["held"] for why in x["why"]))

    def test_a_verifier_defect_costs_its_kit_and_two_hold_every_nominee(self):
        revise = {"decision": "REVISE", "confirmed": 2}
        for audits, released in (({VG: revise}, "T/fresh"), ({VO: None, VG: revise}, None)):
            with self.subTest(audits):
                h = Combined(self)
                h.seed_incumbent("inc")
                h.values = {"inc-h": 11.0, "team-m1-h": 12.0}
                record = h.run(audits=audits)
                self.assertEqual(record["decision"]["released"], released)
                self.assertIn("confirmed 2 defect", record["verifiers"][VG]["defect"])
                if released is None:
                    self.assertEqual(record["shortlist"], [])
                    self.assertTrue(all(any("verifier defect" in w for w in x["why"]) for x in record["held"]))

    def test_the_accounting_names_the_verifiers_and_the_clock(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        budget = h.run()["budget"]
        self.assertEqual(set(budget["verifiers"]), {VO, VG})
        self.assertEqual(budget["clock"]["paused_s"], 0.0)


class HeldEvidenceTests(unittest.TestCase):
    """Missing evidence holds the whole decision, not only the team's nominees."""

    def launch(self, *seeds: str) -> Combined:
        h = Combined(self)
        self.shas = [h.seed_incumbent(tag) for tag in seeds]
        h.values = {"old": 12.0}
        return h

    @staticmethod
    def damage(h) -> None:
        with team_evidence.Required(h.run_dir / TEAM)._open(write=True):
            pass
        (h.run_dir / TEAM / "required.json").write_text("{}")

    def check_nothing_opened(self, h, record) -> None:
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertNotIn("suites", record["evidence"])
        store = coordinator._Run(h.problem, h.ctx(VO)).suite_store
        for name in (VO, VG):
            self.assertIsNotNone(store.available(VALIDATION, run=f"toyknap/R1/{name}", track=name))

    def test_a_damaged_list_lets_no_historical_solver_take_over(self):
        h = self.launch("old", "inc")
        before = []

        def edit(state):
            self.damage(h)
            before.append(h.view()["token"])
        record = h.run(edit=edit)
        self.check_nothing_opened(h, record)
        self.assertIn("damaged", record["decision"]["why"])
        self.assertEqual((h.view()["incumbent"], h.view()["token"]), (self.shas[1], before[0]))

    def test_without_an_eligible_solver_the_guaranteed_chain_still_runs(self):
        h = self.launch()
        record = h.run(edit=lambda state: self.damage(h))
        self.check_nothing_opened(h, record)
        self.assertIsNone(h.view()["incumbent"])
        self.assertTrue(record["fallback"]["sha256"])
        self.assertEqual(h.view()["fallback"], record["fallback"]["sha256"])

    def test_a_list_other_than_the_one_the_shortlist_closed_on_holds(self):
        h = self.launch("old", "inc")

        def edit(state):  # the list and its marker are gone: what is left reads as an empty list
            state["paired"]["required_digest"] = "0" * 64
        record = h.run(edit=edit)
        self.check_nothing_opened(h, record)
        self.assertEqual(h.view()["incumbent"], self.shas[1])

    def test_a_missing_digest_does_not_bypass_the_required_list_check(self):
        h = self.launch("old", "inc")
        record = h.run(edit=lambda state: state["paired"].pop("required_digest"))
        self.check_nothing_opened(h, record)
        self.assertIn("required list", record["decision"]["why"])


class AttainableTests(unittest.TestCase):
    """A solver whose final approval cannot make it the incumbent never takes the release of one that can."""

    def harness(self, *sets) -> Combined:
        real = changes.displaces
        h = Combined(self, sets=list(sets))
        h.displaces = real
        return h

    @staticmethod
    def independent(state) -> None:
        for n in state["paired"]["nominees"]:
            n["review_status"] = registry.INDEPENDENT

    def test_strict_review_without_an_incumbent_releases_the_solver_that_can_be_approved(self):
        h = self.harness('release.independent_review="require"')

        def edit(state):
            self.independent(state)
            first, = state["paired"]["nominees"]
            run = coordinator._Run(h.problem, h.team_ctx(), state=state)
            cand = Candidate(solver=tagged("mixed"), origin="A3", method="m1", parent=first["id"])
            state["paired"]["nominees"].append(first | run.entry(cand, line="mixed", sha256=run.sha_of(cand),
                                                                 review_status=changes.STATUS_CROSS))
        h.values = {"mixed": 14.0}
        with mock.patch.object(paired, "check_nominee", return_value=[]):
            record = h.run(edit=edit)
        self.assertEqual([a["name"] for a in record["apart"]], ["T/mixed"])
        self.assertEqual(record["decision"]["released"], "T/fresh", record["decision"])

    def test_a_mixed_historical_solver_does_not_consume_the_release_of_a_nominee(self):
        h = self.harness()
        old = h.seed_incumbent("old", authors=(OPUS, ASTRA))
        h.seed_incumbent("inc")
        h.values = {"old": 14.0, "team-m1-h": 12.0}
        record = h.run(edit=self.independent)
        row, = [r for r in record["historical"] if r["sha256"] == old]
        self.assertEqual(record["decision"]["released"], "T/fresh", record["decision"])
        self.assertIn("both models wrote it", row["skipped"])

    def test_a_solver_that_cannot_win_keeps_no_reserved_slot(self):
        h = self.harness("paired.plan_historical=1")
        good = h.seed_incumbent("good")
        mixed = h.seed_incumbent("mixed", authors=(OPUS, ASTRA))  # the most recent: first in the rotation
        h.seed_incumbent("inc")
        h.prepare_run()
        self.assertEqual(h.budget["plan"]["historical"], [good])
        self.assertEqual(h.budget["plan"]["routes"][mixed], "ineligible")
        self.assertIn("both models wrote it", next(d["reason"] for d in h.budget["plan"]["deferred"]
                                                    if d["sha256"] == mixed))

    def test_an_archived_solver_of_both_models_is_excluded_and_one_of_one_family_is_measured(self):
        h = self.harness()
        h.seed_incumbent("inc")
        mixed, single = archive(h, "mixed", authors=(OPUS, ASTRA)), archive(h, "single")
        h.values = {"mixed": 14.0, "team-m1-h": 12.0}
        record = h.run(edit=self.independent)
        rows = {r["sha256"]: r for r in record["archived"]}
        self.assertIn("both models wrote it", rows[mixed]["excluded"])
        self.assertEqual(rows[single]["outcome"], "qualified")
        self.assertEqual(record["decision"]["released"], "T/fresh", record["decision"])

    def test_a_historical_solver_of_one_family_still_competes_and_wins(self):
        h = self.harness()
        old = h.seed_incumbent("old")
        h.seed_incumbent("inc")
        h.values = {"old": 14.0}
        record = h.run(edit=self.independent)
        self.assertEqual(record["outcome"]["winner"], f"hist/{old[:12]}")
        self.assertEqual(h.view()["incumbent"], old, record["decision"])


class GuaranteedSolverTests(unittest.TestCase):
    """The final step's chain constructs a solver when the team left nothing usable: the team runs no chain itself."""

    def harness(self, *sets) -> Combined:
        h = Combined(self, sets=list(sets))
        self.built = []

        def construct(problem, f, ctx, *, report=None, previous=None, gate=()):
            ctx.ask("a2:construct", [{"role": "user", "content": "construct"}])
            self.built.append(previous)
            return Candidate(solver=tagged(f"built-{len(self.built)}"), origin="A2 (construction)", method="simple")
        patcher = mock.patch.object(a2, "construct", side_effect=construct)
        patcher.start()
        self.addCleanup(patcher.stop)
        return h

    @staticmethod
    def empty(state) -> None:
        state.update(baseline=None, incumbent=None, fallback=None, candidates=[], verified=[], held=[])
        state["paired"]["nominees"] = []

    def test_a_closed_team_without_any_solver(self):
        h = self.harness()
        record = h.run(edit=self.empty)
        self.assertEqual(len(self.built), 1)
        self.assertEqual(record["fallback"]["tier"], "fallback")
        self.assertEqual(h.view()["fallback"], record["fallback"]["sha256"])
        self.assertIsNone(h.view()["incumbent"])

    def test_a_closed_team_whose_solvers_all_fail_a_public_case(self):
        h = self.harness()
        public = h.problem.public[0].name

        def edit(state):
            h.blocked = {"team": {public}, "built-1": {public}}
        record = h.run(edit=edit)
        self.assertEqual([bool(p) for p in self.built], [False, True])  # the first fails too and is repaired
        self.assertEqual(record["fallback"]["tier"], "fallback")
        self.assertIsNone(record["decision"]["released"])

    def test_a_usable_solver_or_an_incumbent_costs_no_construction(self):
        h = self.harness()
        h.run(improve=False)
        h = self.harness()
        h.seed_incumbent("inc")
        h.run(edit=self.empty)
        self.assertEqual(self.built, [])

    def test_after_the_end_of_the_round_nothing_is_constructed_compared_or_released(self):
        real = time.time
        for left in (self.empty, lambda state: None):
            h = self.harness(f"combined.round_ends_at={real() + 17400:.0f}", "paired.compute_minutes=300")

            def edit(state, left=left):
                left(state)
                patcher = mock.patch("time.time", lambda: real() + 18000)
                patcher.start()
                self.addCleanup(patcher.stop)
            record = h.run(edit=edit)
            mock.patch.stopall()
            self.assertEqual(self.built, [])
            self.assertIsNone(record["decision"]["released"])
            self.assertEqual(bool(record["fallback"]["sha256"]), left is not self.empty)  # what exists is designated


class ProcessDies(BaseException):
    """The watchdog's kill: nothing in the final step catches it."""


class EarlyDesignationTests(unittest.TestCase):
    """What exists is designated before anything slow: a final step that dies later leaves a solver in place."""

    def test_a_last_resort_is_designated_before_the_first_construction(self):
        h = Combined(self)

        def edit(state):
            h.blocked = {"team": {h.problem.public[0].name}}
        with mock.patch.object(a2, "construct", side_effect=ProcessDies), self.assertRaises(ProcessDies):
            h.run(edit=edit)
        self.assertTrue(h.view()["fallback"])

    def test_a_better_construction_replaces_it(self):
        h = Combined(self)

        def edit(state):
            h.blocked = {"team": {h.problem.public[0].name}}
        built = Candidate(solver=tagged("built"), origin="A2 (construction)", method="simple")
        with mock.patch.object(a2, "construct", return_value=built):
            record = h.run(edit=edit)
        self.assertEqual((record["fallback"]["candidate"], record["fallback"]["designated"]), (built.id, True))
        self.assertEqual(h.view()["fallback"], record["fallback"]["sha256"])

    def test_an_active_designation_stays_until_the_chain_ends(self):
        h = Combined(self, sets=["fallback.contenders=1"])

        def edit(state):  # the newer record takes the registry's one place in the pool
            h.good = h.seed_record("good", tier="fallback")
            time.sleep(0.01)
            h.seed_record("newer")
            h.blocked = {tag: {h.problem.public[0].name} for tag in ("team", "newer")}
        with mock.patch.object(a2, "construct", side_effect=ProcessDies), self.assertRaises(ProcessDies):
            h.run(edit=edit)
        self.assertEqual(h.view()["fallback"], h.good)

    def test_a_paired_run_measures_its_pool_at_once_after_the_deadline(self):
        h = Paired(self)
        ctx = Context(run_dir=h.tmp / "final", settings=h.base, python=algo_python(), budget=Budget({}),
                      log=lambda m: None)
        ctx.run_dir.mkdir()
        run, sizes, inner = coordinator._Run(h.problem, ctx), [], coordinator._Run.fallback_measure
        for tag in ("one", "two"):
            run.note_candidate(Candidate(solver=tagged(tag), origin="A2", method="m1"), "test")

        def measure(run, evidence, entries):
            sizes.append(len(entries))
            return inner(run, evidence, entries)
        with mock.patch.object(coordinator._Run, "fallback_measure", autospec=True, side_effect=measure), \
                mock.patch.object(Budget, "remaining_s", return_value=0.0):
            run.rescue("test")
        self.assertEqual(sizes, [2])

    def test_a_paired_run_writes_one_designation(self):
        h = Paired(self)
        ctx = Context(run_dir=h.tmp / "final", settings=h.base, python=algo_python(), budget=Budget({}),
                      log=lambda m: None)
        ctx.run_dir.mkdir()
        run = coordinator._Run(h.problem, ctx)
        run.note_candidate(Candidate(solver=tagged("only"), origin="A2", method="m1"), "test")
        h.blocked = {"only": {h.problem.public[0].name}}
        with mock.patch.object(run, "construct", return_value=None):
            run.rescue("test")
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["fallback_serial"], 1)

    def test_after_the_round_the_first_solver_measured_is_designated_before_the_rest(self):
        h = Combined(self)
        real, inner, sizes = time.time, coordinator._Run.fallback_measure, []

        def measure(run, evidence, entries):
            sizes.append(len(entries))
            if len(sizes) > 1:
                raise ProcessDies
            return inner(run, evidence, entries)

        def edit(state):
            state["paired"]["closed"] = None
            coordinator._Run(h.problem, h.team_ctx(), state=state).note_candidate(
                Candidate(solver=tagged("second"), origin="A3", method="m1"), "test")
            patcher = mock.patch("time.time", lambda: real() + 10 ** 6)
            patcher.start()
            self.addCleanup(patcher.stop)
        with mock.patch.object(coordinator._Run, "fallback_measure", autospec=True, side_effect=measure), \
                mock.patch.object(coordinator._Run, "within_round", lambda run, at: 1.0), \
                self.assertRaises(ProcessDies):
            h.run(edit=edit)
        self.assertEqual(sizes[0], 1)
        self.assertGreater(sizes[1], 1)
        self.assertTrue(h.view()["fallback"])


class RoundEndTests(unittest.TestCase):
    """No step grants itself time past the end of the round; without one, a late step keeps its grace."""

    def deadlines(self, ends: float) -> list[float]:
        """The deadline each step that may start late works under, 60 s before the problem's own."""
        h = Combined(self, sets=[f"combined.round_ends_at={ends:.0f}"] if ends else [])
        seen = []

        def note(run, *args, **kw):
            seen.append(run.ctx.budget.deadline)
            return {"passed": False, "why": "stopped here"}
        ctx = Context(run_dir=h.tmp / "final", settings=h.settings(None), python=algo_python(),
                      budget=Budget({}, time.time() + 60), log=lambda m: None)
        ctx.run_dir.mkdir()
        run = coordinator._Run(h.problem, ctx)
        run.st["incumbent"] = {"id": "x"}
        with mock.patch.object(coordinator._Run, "_release", autospec=True, side_effect=note):
            run.release(grace=True)
        with mock.patch.object(coordinator._Run, "fallback_evidence", autospec=True, side_effect=note), \
                mock.patch.object(coordinator._Run, "fallback_docker", return_value=[{"tier": "fallback"}]), \
                mock.patch.object(coordinator._Run, "fallback_ranking", return_value=[]):
            run.rescue("late", pool=[{"name": "x", "text": ""}])
        with mock.patch.object(coordinator._Run, "rescue", autospec=True, side_effect=note):
            coordinator.rescue_phase(h.problem, ctx)
        return seen

    def test_release_and_rescue_end_with_the_round(self):
        ends = round(time.time() + 120)
        self.assertEqual(self.deadlines(ends), [ends] * 3)
        self.assertTrue(all(at > ends + 300 for at in self.deadlines(0)))

    def test_c5_does_not_start_after_the_end(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        h.values = {"team-m1-h": 12.0}
        with mock.patch.object(coordinator._Run, "within_round", lambda run, at: min(at, 1.0)), \
                mock.patch.object(paired, "_c5", side_effect=AssertionError):
            record = h.run()
        self.assertEqual(record["outcome"]["winner"], "T/fresh")
        self.assertIn("the round ended before C5", record["decision"]["why"])


class ResumeTests(unittest.TestCase):
    def settled(self, h) -> bool:
        return paired.settled(h.base, h.problem, h.run_dir)

    def test_a_missing_approval_is_no_verdict_and_a_rejection_is(self):
        def out(role, messages, model):
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)

        def other(role, messages, model):  # another model answered in its place
            return approval(messages), {"answered_model": "some-other-model"}

        def veto(role, messages, model):
            return approval(messages, decision="REVISE")

        def other_veto(role, messages, model):
            return approval(messages, decision="REVISE"), {"answered_model": "some-other-model"}

        for reply, settled in ((out, False), (other, False), (veto, True), (other_veto, True)):
            with self.subTest(reply=reply.__name__):
                h = Combined(self)
                h.seed_incumbent("inc")
                h.values = {"team-m1-h": 12.0}
                llm.set_responder(responder(release=reply))
                record = h.run()
                self.assertEqual((record["release"]["outcome"], record["decision"]["released"]), ("hold", None))
                self.assertEqual(self.settled(h), settled)

    def test_a_missing_approval_of_a_historical_winner_is_no_verdict(self):
        for decision, settled in ((None, False), ("REVISE", True)):
            with self.subTest(settled=settled):
                h = Combined(self)
                h.seed_incumbent("old")
                h.seed_incumbent("inc")
                h.values = {"old": 14.0}

                def reply(role, messages, model, decision=decision):
                    if decision is None:
                        raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)
                    return approval(messages, decision=decision)
                llm.set_responder(responder(release=reply))
                record = h.run()
                self.assertTrue(record["decision"]["historical"])
                self.assertEqual(self.settled(h), settled)

    def test_an_extreme_final_case_advises(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        h.values = {"team-m1-h": 12.0}
        h.blocked = {"team-m1-h": {f"final{a}-k0" for a in range(5)}}
        self.assertEqual(h.run()["release"]["outcome"], "pass")

    def test_a_confirmed_c5_failure_is_settled(self):
        h = Combined(self, sets=['combined.extremes="block"'])
        h.seed_incumbent("inc")
        h.values = {"team-m1-h": 12.0}
        h.blocked = {"team-m1-h": {f"final{a}-k0" for a in range(5)}}
        self.assertEqual(h.run()["release"]["outcome"], "block")
        self.assertTrue(self.settled(h))

    def test_only_a_problem_with_a_passing_solver_is_settled(self):
        for blocked, tier in (({"case"}, "fallback"), ({"public"}, "last-resort")):
            with self.subTest(tier=tier):
                h = Combined(self)

                def edit(state, h=h, blocked=blocked):
                    names = {h.problem.public[0].name} if blocked == {"public"} else \
                        {f"{v}-{n}-d0" for v in (VO, VG) for n in ("val-0", "adv-x")}
                    h.blocked = {"team": names}
                with mock.patch.object(a2, "construct", side_effect=RuntimeError("no model answers")):
                    record = h.run(edit=edit)
                self.assertIsNone(record["decision"]["released"])
                self.assertEqual(record["fallback"]["tier"], tier)
                self.assertEqual(self.settled(h), tier == "fallback")

    def test_a_passing_designation_of_another_run_keeps_a_veto_settled(self):
        h = Combined(self)
        llm.set_responder(responder(release=lambda role, messages, model: approval(messages, decision="REVISE")))
        record = h.run()
        self.assertEqual((record["release"]["outcome"], record["fallback"]["tier"]), ("hold", "fallback"))
        self.assertTrue(self.settled(h))
        self.assertNotEqual(h.seed_record("other", tier="fallback"), record["fallback"]["sha256"])
        self.assertTrue(self.settled(h))
        h.seed_record("worse", tier="last-resort")
        self.assertFalse(self.settled(h))

    def test_only_a_measured_and_finished_decision_is_settled(self):
        h = Combined(self)
        h.seed_incumbent("inc")
        h.values = {"team-m1-h": 12.0}
        h.run()
        self.assertTrue(self.settled(h))
        path = h.run_dir / "final" / "paired.json"
        record = json.loads(path.read_text())
        for change in ({"seconds": None}, {"outcome": {"outcome": "hold"}}):  # killed before its end; missing evidence
            path.write_text(json.dumps({k: v for k, v in (record | change).items() if v is not None}))
            self.assertFalse(self.settled(h))
        cut = Combined(self)
        cut.run(improve=False)  # the team never closed: nothing was measured
        self.assertFalse(self.settled(cut))


class CutShortTests(unittest.TestCase):
    """The round ended after the baseline wave: the team never closed."""

    def test_the_problem_still_gets_the_team_baseline_as_its_fallback(self):
        h = Combined(self)
        record = h.run(improve=False)
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIsNone(record["decision"]["released"])
        self.assertTrue(record["fallback"]["team_pool"])
        self.assertTrue(record["fallback"]["sha256"])
        self.assertEqual(h.view()["fallback"], record["fallback"]["sha256"])
        self.assertIsNone(h.view()["incumbent"])

    def test_an_eligible_incumbent_stays(self):
        h = Combined(self)
        inc = h.seed_incumbent("inc")
        record = h.run(improve=False)
        self.assertIsNone(record["fallback"])
        self.assertEqual(h.view()["incumbent"], inc)

    def test_a_baseline_of_another_protocol_is_not_trusted(self):
        h = Combined(self)

        def foreign(state):
            state["protocol"]["baseline"]["digest"] = "0" * 64
        built = Candidate(solver=tagged("built"), origin="A2 (construction)", method="simple")
        with mock.patch.object(a2, "construct", return_value=built) as construct:
            record = h.run(improve=False, edit=foreign)
        construct.assert_called_once()
        self.assertFalse(record["fallback"]["team_pool"])
        self.assertEqual(record["fallback"]["candidate"], built.id)

    def test_a_paired_run_that_never_closed_gets_no_fallback_of_this_mode(self):
        h = Paired(self)
        h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        record = paired.finalize(h.problem, h.run_dir, python=algo_python(), sets=h.sets, log=lambda m: None,
                                 root=h.tmp)
        self.assertNotIn("fallback", record)


class ArchiveTests(unittest.TestCase):
    def package(self, code: str, slug: str = "p1") -> Path:
        out = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        folder = out / "algorithms" / slug
        folder.mkdir(parents=True)
        (folder / "solve.py").write_text(code)
        return out

    def test_the_upload_limits_are_checked(self):
        self.assertEqual(submission.archive_problems(self.package("import json\nimport numpy\n"), ["p1"]), [])
        for code, text in (("import torch\n", "torch"), ("import highspy\nimport ortools\n", "both highspy"),
                           ("def (", "cannot be parsed")):
            self.assertIn(text, submission.archive_problems(self.package(code), ["p1"])[0])
        with mock.patch.object(submission, "MAX_ARCHIVE_BYTES", 10):
            self.assertIn("over the limit", submission.archive_problems(self.package("x = 1\n"), ["p1"])[0])

    def test_a_complete_archive_needs_every_problem(self):
        out = self.package("x = 1\n", "toyknap")
        submission.manifest_path(out).write_text(json.dumps({"data": "/nowhere"}))
        self.addCleanup(submission.manifest_path(out).unlink)
        problems = [toy_problem(), replace(toy_problem(), slug="other")]
        with mock.patch.object(submission, "_verify", return_value=[]), \
                mock.patch.object(submission.problem_loader, "load_all", return_value=problems):
            self.assertTrue(submission.verify(None, out)["ok"])
            found = submission.verify(None, out, complete=True)
        self.assertEqual(found["problems"], ["no solver for ['other']: the archive is not complete"])


class ColdStartTests(unittest.TestCase):
    @unittest.skipUnless(algo_python() and config.load().evolve_python.is_file(), "needs the algorithm environments")
    def test_problems_without_history_are_scheduled_baseline_first(self):
        team = types.ModuleType("fora.team")
        team.Team = coordinator._Run
        with mock.patch.dict(sys.modules, {"fora.team": team}), mock.patch("fora.team", team, create=True), \
                mock.patch.object(preflight, "COLD", 3):
            found = preflight.check(team=True, cold=True)
        self.assertEqual([p["slug"] for p in found["problems"]], ["cold-01", "cold-02", "cold-03"])
        self.assertTrue(found["schedule"]["baselines_first"])
        self.assertTrue(all(p["control"] is None and p["designation"] is None for p in found["problems"]))
        self.assertEqual({r for p in found["problems"] for r in p["author_review"].values()},
                         {(OPUS, ASTRA), (ASTRA, OPUS)})

    def test_the_launch_profile_sets_every_advanced_strategy(self):
        chosen = preflight.profile(540, team=True)
        for name in ("alns", "relaxation", "hybrid"):
            self.assertIn(f"strategy.{name}=true", chosen)
        self.assertIn("combined.enabled=true", chosen)
        self.assertNotIn("combined.enabled=true", preflight.profile(540))


class HostTests(unittest.TestCase):
    def test_one_team_and_its_verifiers_start_no_more_solver_runs_than_two_tracks(self):
        load = rounds.host_load(on())
        self.assertLessEqual(load["team"]["peak"], load["two_tracks"]["peak"])

    def test_the_verifier_settings_load_as_finalize_loads_them(self):
        h = Combined(self)
        h.prepare_run()
        pinned = coordinator.parse_sets([*h.sets, f"run.paired={h.run_dir / paired.PIN}"])
        self.assertEqual(tracks._load(pinned, VG, h.tmp).models("a5"), [ASTRA])


if __name__ == "__main__":
    unittest.main()
