"""The team coordinator of a combined run (fora/team.py; docs/COMBINED.md, "The team coordinator"), offline.

A whole run from launch to release: the real queue, pools, casting, required list, change reviews, ledger, final step,
C5 and C5A; the models, the solvers' runs and A6's loops are scripted. Every author call and every review goes through
the fake transport, so who wrote and who reviewed is read from real call records."""

import json
import threading
import time
import unittest
import urllib.error
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import changes, combined, config, coordinator, engine, lessons, llm, paired, registry, tasks, team, team_evidence
from fora.agents import a1_formulation as a1
from fora.agents import a2_programmer as a2
from fora.agents import a3_evolution as a3
from fora.agents import a4_research as a4
from fora.agents import a5_checker as a5
from fora.types import (HOLD, PASS, REGRESSION, REVISE, TRAIN, VALIDATION, BudgetExceeded, Candidate, Case, Finding,
                        Review, Strengthening)
from tests.support import algo_python
from tests.test_changes import Model, sha_of
from tests.test_combined_run import VG, VO, Combined
from tests.test_coord_flow import formulation
from tests.test_paired import ASTRA, OPUS, Paired, approval, tag_of, tagged

SIDE = {OPUS: "opus", ASTRA: "gpt"}
FORMULATE = a1.formulate  # the harness replaces it
CUTS = "def separate(instance, point, round_index):\n    return []\n"


class TeamRun(Paired):
    """Paired's scripted agents under fora.team. A solver's TAG says who wrote what: "gpt-m1-h(opus)" is GPT's build of
    m1 improved by Opus's A3. `defeats`: TAG prefixes the next probe defeats, each with a new witnessed case."""

    verifier = Combined.verifier
    finalize = Combined.finalize
    view = Combined.view

    def __init__(self, test, *, sets=(), cuts: bool = False):
        super().__init__(test, sets=["combined.enabled=true", "paired.compute_minutes=600", *sets])
        self.model = Model()
        self.gone: set = set()  # sides whose provider is out
        self.on_call = lambda role, side: None
        llm.set_responder(self.respond)
        self.defeats: list[str] = []
        self.probed: list[tuple] = []
        self.refuted = False  # what the fixed validator says of A4's cuts
        self.holds: dict = {}
        self.wrote: list[tuple] = []  # (role, side, what) of every author call
        self.evolved = 0
        for target, name, fn in (
                (team_evidence, "prepare", self.two_verifiers), (team_evidence, "training_cases", self.training),
                (team_evidence, "probe", self.probe), (a4, "applicable", lambda c: cuts),
                (a4, "research", self.research), (a4, "certify", self.certify),
                (a5, "review_validity", self.review_proof), (a1, "revise", self.revise),
                (a2, "integrate", self.add_cuts)):
            patcher = mock.patch.object(target, name, side_effect=fn)
            patcher.start()
            test.addCleanup(patcher.stop)

    # --- the transport
    def respond(self, role, messages, model):
        side = SIDE[model]
        self.on_call(role, side)
        if side in self.gone:
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)
        return self.model(role, messages, model)

    def side(self, ctx) -> str:
        return SIDE[ctx.settings.models("a2")[0]]

    # --- evidence
    def two_verifiers(self, run):
        if run.kit is None:
            for name in (VO, VG):
                self.verifier(name, self.holds.get(name, {"decision": PASS, "confirmed": 0}))
            run.set_kit(self.kit)
        return run.kit

    def training(self, run):
        if not (run.st.get("cases") or {}).get(TRAIN):
            run.record_datasets([Case(f"train-{i}", self.variant(f"team/train-{i}"), 5, TRAIN) for i in range(2)], {})
        return []

    def witness(self, name: str) -> Case:
        """A new valid case whose witness the published checker accepts (one item of value 7)."""
        self.count += 1
        path = self.tmp / "cases" / f"{name}-{self.count}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"capacity": 10 + self.count, "items": [{"id": 1, "weight": 6, "value": 7}]}))
        solution = path.with_suffix(".witness.json")
        solution.write_text(json.dumps({"objective_value": 7.0, "chosen": [1]}))
        return Case(f"{name}-{self.count}", str(path), 5, REGRESSION, expected={
            "feasible": True, "witness": str(solution), "witness_objective": 7.0})

    def probe(self, run, solvers, *, required, until=None):
        self.probed.append(tuple(tag_of(c.solver) for c in solvers.values()))
        for prefix in list(self.defeats):
            if any(tag_of(c.solver).startswith(prefix) for c in solvers.values()):
                self.defeats.remove(prefix)
                self.block(run, required, prefix)
        return {}

    def block(self, run, required, *prefixes) -> Case:
        case = self.witness("late")
        for prefix in prefixes:
            self.blocked.setdefault(prefix, set()).add(case.name)
        team_evidence.block(run, required, [case], "A6 defeated it")
        return case

    # --- authors: each asks the transport, then leaves its mark
    def formulate(self, problem, ctx):
        ctx.ask("a1", [{"role": "user", "content": "formulate"}])
        return formulation(1)

    def revise(self, problem, f, review, ctx):
        ctx.ask("a1", [{"role": "user", "content": "revise"}])
        return replace(f, version=f.version + 1)

    def build(self, problem, f, m, ctx, gate=()):
        ctx.ask("a2:build", [{"role": "user", "content": "build"}])
        self.wrote.append(("build", self.side(ctx), m.name))
        self.count += 1
        return Candidate(solver=tagged(f"{self.side(ctx)}-{m.name}"), origin="A2", method=m.name)

    def repair(self, problem, f, cand, rev, ctx, report=None, gate=()):
        ctx.ask("a2:repair", [{"role": "user", "content": "repair"}])
        self.wrote.append(("repair", self.side(ctx), tag_of(cand.solver)))
        return replace(cand, solver=tagged(f"{tag_of(cand.solver)}-r({self.side(ctx)})"), parent=cand.id, metrics={})

    def evolve(self, problem, baseline, f, train, refs, ctx, *, out_dir, iterations, top=3, seed_offset=0,
               start_level=None):
        ctx.ask("a3", [{"role": "user", "content": "evolve"}])
        self.wrote.append(("evolve", self.side(ctx), tag_of(baseline.solver)))
        self.evolved += 1
        self.kinds = {c.kind for c in train}
        return [Candidate(solver=tagged(f"{tag_of(baseline.solver)}-h({self.side(ctx)})"), origin="A3",
                          method=baseline.method, parent=baseline.id, strengthening=baseline.strengthening,
                          metrics={"train_quality": 1.1})]

    def research(self, problem, f, base, cases, refs, known, ctx, *, out_dir, iterations):
        ctx.ask("a4", [{"role": "user", "content": "cuts"}])
        self.wrote.append(("cuts", self.side(ctx), tag_of(base.solver)))
        return [Strengthening(code=f"# cuts by {self.side(ctx)}\n{CUTS}", families=["F"], arguments={"F": "valid"})]

    def certify(self, problem, base, module, *_args):
        if self.refuted:
            row = {"status": "refuted", "witness": "w"}
        else:
            clean = {"status": "certified", "distinct": 1, "checked": 1, "certified": 1, "open": 0, "unchecked": 0,
                     "unmapped": 0, "malformed": 0}
            row = {"status": "open", "checks": {"kind": "sample", "instances": {"tiny-a": clean}}}
        module.admission = {"F": row}
        return module

    def review_proof(self, *args, **kw):
        self._ctx_of(args, kw).ask("a5:critique", [{"role": "user", "content": "the proof"}])
        return Review("C4", PASS, "family F", evidence={"verdict": {"verdict": "sound", "covered": True, "gaps": []}})

    def add_cuts(self, problem, solver, code, ctx):
        if solver.strengthening:
            return None, "it holds a module"
        return replace(solver, strengthening=code, origin="A2+A4", parent=solver.id, metrics={}), "compatible"

    # --- the run
    def launch(self):
        self.pin, self.budget = paired.prepare(self.base, self.problem, self.run_dir, python=algo_python(),
                                               log=lambda m: None)

    def coordinator(self) -> team.Team:
        found = coordinator.runner_of(self.problem, self.ctx(combined.TEAM))
        assert type(found) is team.Team
        return found

    def phases(self) -> None:
        self.coordinator().baseline_phase()
        self.coordinator().improve_phase()  # a new process per phase

    def run(self) -> dict:
        self.launch()
        self.phases()
        return self.finalize()

    @property
    def st(self) -> dict:
        return self.state(combined.TEAM)

    @property
    def nominees(self) -> dict[str, dict]:
        return {tag_of(self.text(n)): n for n in self.st["paired"]["nominees"]}

    def text(self, entry: dict) -> str:
        return (self.run_dir / combined.TEAM / Path(entry["path"]).with_name("solve.py")).read_text()

    def ledger(self) -> changes.Ledger:
        return changes.Ledger(self.run_dir / combined.TEAM, config.paired_pair(self.base.paired))

    def errors(self) -> list:
        return [e for e in self.st["history"] if e["event"] == "exception"]


class Base(unittest.TestCase):
    def team(self, **kw) -> TeamRun:
        return TeamRun(self, **kw)


class MixedAuthorTests(Base):
    """Acceptance: either writer resumes the other's approved solver and both appear in the released finalist."""

    def test_a_solver_of_both_models_is_built_improved_twice_reviewed_and_released(self):
        h = self.team()
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        record = h.run()
        self.assertEqual(h.errors(), [])
        # GPT builds; Opus extends GPT's accepted baseline; GPT goes on from Opus's accepted improvement
        self.assertEqual([w for w in h.wrote if w[0] != "cuts"],
                         [("build", "gpt", "m1"), ("evolve", "opus", "gpt-m1"), ("evolve", "gpt", "gpt-m1-h(opus)")])
        best = h.nominees["gpt-m1-h(opus)-h(gpt)"]
        chain = h.ledger().coverage(best["sha256"])
        self.assertEqual(chain.problems, ())
        self.assertEqual([c.writer for c in chain.chain], ["gpt", "opus", "gpt"])
        self.assertEqual([c.reviewer_models for c in chain.chain], [(OPUS,), (ASTRA,), (OPUS,)])
        self.assertEqual(best["review_status"], changes.STATUS_CROSS)
        self.assertEqual(h.nominees["gpt-m1"]["review_status"], registry.INDEPENDENT)
        # one comparison; C5A asks both models about the whole program; released as cross-reviewed
        self.assertEqual(record["decision"]["sha256"], best["sha256"], record["decision"])
        self.assertEqual(h.view()["incumbent"], best["sha256"])
        self.assertEqual(registry.review_status(h.base, registry.key_of(h.problem, h.base), best["sha256"]),
                         changes.STATUS_CROSS)
        approvals = {model for role, model, _ in h.model.asked if role == a5.APPROVAL_ROLE}
        self.assertEqual(approvals, {OPUS, ASTRA})

    def test_a_mixed_solver_whose_critique_is_missing_is_not_settled_and_a_veto_is(self):
        def out(messages):
            raise urllib.error.HTTPError("http://proxy", 503, "unavailable", {}, None)

        def other(messages):  # another model answered in its place
            return approval(messages), {"answered_model": "some-other-model"}

        for replies, settled in (({OPUS: out}, False), ({OPUS: other}, False),
                                 ({OPUS: lambda m: approval(m, decision="REVISE")}, True),
                                 ({OPUS: out, ASTRA: lambda m: approval(m, decision="REVISE")}, True)):
            with self.subTest(replies=list(replies), settled=settled):
                h = self.team(sets=["combined.search_phases=1"])
                h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
                h.model.release = lambda messages, model, r=replies: r.get(model, approval)(messages)
                record = h.run()
                self.assertEqual(record["release"]["outcome"], "hold")
                self.assertEqual(record["fallback"]["tier"], "fallback")
                self.assertEqual(paired.settled(h.base, h.problem, h.run_dir), settled)

    def test_a_critique_that_fails_before_any_answer_is_no_verdict(self):
        for values in ({"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}, {"gpt-m1": 12.0, "gpt-m1-h(opus)": 11.0}):
            with self.subTest(values=values):  # both critiques of a mixed solver; the one of a single family's
                h = self.team(sets=["combined.search_phases=1"])
                h.values = values
                with mock.patch.object(a5, "approve_release", side_effect=BudgetExceeded("no budget left")):
                    record = h.run()
                self.assertEqual(record["release"]["outcome"], "hold")
                self.assertTrue(record["release"]["approval"]["requested"])
                self.assertFalse(paired.settled(h.base, h.problem, h.run_dir))

    def test_two_proposals_make_one_formulation_reviewed_by_the_other_side(self):
        h = self.team()
        h.run()
        asked = [(role, SIDE[model]) for role, model, _ in h.model.asked if role in ("a1", "a5:critique")]
        self.assertEqual({s for r, s in asked[:2]}, {"opus", "gpt"})
        for side in config.SIDES:
            self.assertTrue((h.run_dir / combined.TEAM / f"a1/proposal-{side}.json").is_file())
        binding = json.loads(next((h.run_dir / combined.TEAM / "reviews").glob("C0-*.binding.json")).read_text())
        writer = h.st["formulator"]
        self.assertEqual(binding["reviewer_models_used"], [ASTRA if writer == "opus" else OPUS])

    def test_parallel_proposals_keep_their_own_files_and_start_no_second_literature_stage(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.ctx.memory = None
        run.ctx.settings.run = run.ctx.settings.run | {"literature": True}
        together = threading.Barrier(2)

        def ask(ctx, role, messages, parse):  # each writes its files only when both have answered
            ctx.ask(role, messages)
            found = replace(formulation(1), notes=f"by {h.side(ctx)}")
            together.wait(10)
            return found

        with mock.patch.object(a1, "formulate", FORMULATE), mock.patch.object(a1, "_ask_json", side_effect=ask), \
                mock.patch.object(a1.literature_stage, "review", return_value=None) as stage:
            run.propose()
        self.assertEqual(stage.call_count, 1)  # it failed once: the proposals go on without a dossier
        for side in config.SIDES:
            folder = h.run_dir / combined.TEAM / "a1" / side
            self.assertEqual(json.loads((folder / "formulation-v1.json").read_text())["notes"], f"by {side}")
            self.assertTrue((folder / "literature.json").is_file())

    def test_every_review_was_answered_by_the_side_opposite_the_writer(self):
        h = self.team(cuts=True)
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.run()
        found = 0
        for path in (h.run_dir / combined.TEAM / "reviews").glob("*.binding.json"):
            b = json.loads(path.read_text())
            if b.get("reviewer_models_used"):
                found += 1
                self.assertFalse(set(b["reviewer_models_used"]) & set(b["author_models_used"]), path.name)
        self.assertGreater(found, 5)

    def test_discovery_builds_even_with_an_eligible_pinned_solver(self):
        h = self.team()
        old = h.seed_incumbent("inc")
        h.launch()
        with mock.patch.object(team.Team, "adopt_incumbent", side_effect=AssertionError("adoption")), \
                mock.patch.object(coordinator._Run, "history_start", side_effect=AssertionError("prior history")), \
                mock.patch.object(coordinator._Run, "seed_records", side_effect=AssertionError("inherited source")):
            run = h.coordinator()
            self.assertTrue(combined.discovery(run.ctx.settings))
            self.assertEqual(run.seed_records(set()), ([], []))
            self.assertFalse(run.seed_permission(old)[0])
            run.baseline_phase()
            self.assertEqual(h.errors(), [])
            self.assertEqual(tag_of(h.text(h.st["baseline"])), "gpt-m1")
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertTrue(h.st["paired"]["independent"])
        self.assertEqual(h.st["paired"]["pin"]["sha256"], old)
        self.assertNotIn(old, [n["sha256"] for n in h.st["paired"]["nominees"]])

    def test_the_pinned_incumbent_is_the_baseline_and_its_approval_the_root(self):
        h = self.team(sets=["combined.independent=false"])
        sha = h.seed_incumbent("inc")
        with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
            h.values = {"inc": 10.0, "inc-h(opus)": 12.0}
            h.launch()
            h.coordinator().baseline_phase()
            self.assertEqual(tag_of(h.text(h.st["baseline"])), "inc")
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        root = h.ledger().coverage(sha).chain[0]
        self.assertEqual((root.kind, root.approval), (changes.ROOT, registry.INDEPENDENT))
        self.assertNotIn(sha, [n["sha256"] for n in h.st["paired"]["nominees"]])

    def test_a_resumed_phase_goes_on_from_its_records(self):
        h = self.team()
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        h.launch()
        h.coordinator().baseline_phase()
        first = team.Team.search_phase
        with mock.patch.object(team.Team, "search_phase", autospec=True, side_effect=lambda run, k, parent: (
                first(run, k, parent) if k == 0 else (_ for _ in ()).throw(KeyboardInterrupt()))):
            with self.assertRaises(KeyboardInterrupt):
                h.coordinator().improve_phase()
        h.coordinator().improve_phase()
        self.assertEqual([t for t in h.coordinator().cast.queue.open() if t.kind != tasks.REVIEW], [])
        self.assertEqual([w for w in h.wrote if w[0] == "evolve"],
                         [("evolve", "opus", "gpt-m1"), ("evolve", "gpt", "gpt-m1-h(opus)")])
        self.assertIn("gpt-m1-h(opus)-h(gpt)", h.nominees)


    def test_a_phase_killed_in_its_search_starts_again(self):
        h = self.team()
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        h.launch()
        h.coordinator().baseline_phase()
        with mock.patch.object(a3, "evolve", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            h.coordinator().improve_phase()
        with mock.patch.object(tasks, "_PROCESS", "the next process"):
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w for w in h.wrote if w[0] == "evolve"],
                         [("evolve", "opus", "gpt-m1"), ("evolve", "gpt", "gpt-m1-h(opus)")])
        board = h.coordinator().cast.queue.board().entries.values()
        self.assertEqual([e.task.id for e in board if e.status == tasks.RUNNING], [])


class IntegrationTests(Base):
    def test_cuts_are_the_mathematics_writers_change_on_an_accepted_parent(self):
        h = self.team(cuts=True, sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        evaluate = h.evaluate
        better = {"C": 11.5, "HC": 13.0}

        def with_cuts(source, cases, **kw):
            report = evaluate(source, cases, **kw)
            if "# cuts by" in source:
                gain = better["HC" if "-h(opus)" in tag_of(source) else "C"]
                report = type(report)([replace(r, objective=gain, claimed=gain) if r.ok else r for r in report.results])
            return report

        with mock.patch.object(engine, "evaluate", side_effect=with_cuts):
            h.launch()
            h.phases()
        self.assertEqual(h.errors(), [])
        best = next(n for n in h.st["paired"]["nominees"] if n["variant"] == "HC")
        chain = h.ledger().coverage(best["sha256"]).chain
        self.assertEqual([c.writer for c in chain], ["gpt", "opus", "gpt"])  # B, Opus's H, GPT's cuts on H
        self.assertEqual(chain[-1].parents, (chain[-2].result,))

    def test_an_invalid_cut_never_enters_the_portfolio(self):
        h = self.team(cuts=True, sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.refuted = True
        h.launch()
        h.phases()
        self.assertEqual(h.errors(), [])
        self.assertTrue(h.st["hypotheses"])
        self.assertTrue(h.st["paired"]["nominees"])
        for n in h.st["paired"]["nominees"]:
            self.assertNotIn("# cuts by", h.text(n))


class ApprovalTests(Base):
    """No program counts before C0 approved the formulation and C1 the first run (review finding 01)."""

    def test_nothing_is_built_or_released_on_a_formulation_c0_did_not_approve(self):
        for decision in (HOLD, REVISE):
            with self.subTest(decision):
                h = self.team()
                h.reviews["review_formulation"] = [decision] * 30
                built = Candidate(solver=tagged("built"), origin="A2 (construction)", method="simple")
                with mock.patch.object(a2, "construct", return_value=built):
                    record = h.run()
                self.assertEqual(h.errors(), [])
                self.assertEqual(h.wrote, [])
                self.assertEqual(h.ledger().rows(), [])
                self.assertIsNone(record["decision"]["released"])
                self.assertIsNone(h.view()["incumbent"])
                self.assertTrue(any("C0" in why for why in h.st["unresolved"]), h.st["unresolved"])
                chosen = h.view()["fallback"]  # the final step constructs one, flagged
                self.assertTrue(chosen)
                self.assertEqual((record["fallback"]["sha256"], record["fallback"]["source"]), (chosen, "construction"))

    def c0(self, *found):
        """A run whose C0 answers `found` in turn, then PASS: (run, formulation versions it was asked about)."""
        h, asked, left = self.team(), [], list(found)

        def review(problem, kit, f, ctx):
            asked.append(f.version)
            ctx.ask("a5:critique", [{"role": "user", "content": "C0"}])
            return left.pop(0) if left else Review("C0", PASS, "x")

        with mock.patch.object(a5, "review_formulation", side_effect=review):
            h.launch()
            h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        return h, asked

    def test_a_hold_on_a1s_open_points_asks_a1_for_a_revision(self):
        def hold(owner="A1", said=HOLD):
            return Review("C0", HOLD, "x", findings=[Finding("R2 is not argued", owner)],
                          evidence={"critique": "ok", "critique_decision": said} if said else {})

        h, asked = self.c0(hold())
        self.assertEqual(([v - asked[0] for v in asked], h.st["formulation"]["c0"]), ([0, 1], PASS))
        self.assertTrue(h.st["baseline"])
        limit = int(config.load().budget.get("formulation_revisions", 2))
        h, asked = self.c0(*[hold()] * 30)
        self.assertEqual((len(asked), h.wrote), (limit + 1, []))
        for other in (hold(owner="A5"), hold(said=None), hold(said=PASS)):  # PASS: held by the independence guard
            h, asked = self.c0(*[other] * 30)
            self.assertEqual((len(asked), h.st["formulation"]["c0"], h.wrote), (1, HOLD, []))

    def test_the_next_phase_asks_c0_again(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.reviews["review_formulation"] = [HOLD]
        h.launch()
        h.coordinator().baseline_phase()
        self.assertEqual((h.wrote, h.st["formulation"]["c0"]), ([], HOLD))
        h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.st["formulation"]["c0"], PASS)
        self.assertIn("gpt-m1", h.nominees)

    def waiting(self, *decisions):
        """A run whose C0 reviewer is out until the other side has written a draft."""
        h = self.team()
        h.reviews["review_formulation"] = list(decisions)
        writer = []

        def provider(role, side):
            if role == "a5:critique" and not writer:
                writer.append(combined.opposite(side))
                h.gone = {side}

        def back(run, what, longest=None):
            self.assertTrue([w for w in h.wrote if w[0] == "build"], what)
            h.gone = set()
            for side in config.SIDES:
                run.cast.answered(side)

        h.on_call = provider
        h.launch()
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w[1] for w in h.wrote if w[0] == "build"][:1], writer)
        return h

    def test_a_draft_written_while_c0_waits_counts_after_c0_and_c1_passed(self):
        h = self.waiting()
        passed = [e["stage"] for e in h.st["history"] if e.get("decision") == PASS or e["event"] == "accepted"]
        self.assertLess(max(passed.index(c) for c in ("C0", "C1", "C2")), passed.index("change"))
        self.assertEqual(len(h.ledger().rows()), 1)

    def test_a_draft_written_while_c0_waited_never_counts_when_c0_refuses(self):
        h = self.waiting(*[REVISE] * 30)
        self.assertEqual(h.ledger().rows(), [])
        self.assertIsNone(h.st.get("baseline"))
        self.assertEqual(h.st["pending"], {})

    def test_a_c0_that_waits_is_asked_before_the_first_program_counts(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.prepare_inputs()
        run.set_pending(f"formulation v{run.reviewed.version}", "C0", run.st["formulator"])
        run.st["formulation"]["c0"] = HOLD
        h.reviews["review_formulation"] = [REVISE]  # the correction makes the draft's C2 a judgement on an old model
        run.develop(run.reviewed.methods[0])
        self.assertEqual(run.st["formulation"]["c0"], PASS)
        self.assertEqual((h.ledger().rows(), [r["checkpoint"] for r in run.pending.values()]), ([], ["C2"]))
        self.assertTrue(run.reviewers_back())
        self.assertEqual(len(h.ledger().rows()), 1)

    def test_a_refused_revision_leaves_the_approved_formulation_in_force(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.prepare_inputs()
        approved = run.reviewed.version
        run.set_reviewed(replace(run.reviewed, version=approved + 1), Review("C0", REVISE, "x"))
        self.assertEqual((run.reviewed.version, run.st["formulation"]["c0"]), (approved, PASS))
        run.set_pending(f"formulation v{approved + 1}", "C0", "opus")  # its reviewer is out: it waits
        run.set_reviewed(replace(run.reviewed, version=approved + 1), Review("C0", HOLD, "x"))
        self.assertEqual((run.reviewed.version, run.st["formulation"]["c0"]), (approved + 1, HOLD))

    def test_a_correction_that_c0_approves_during_a_search_stays_in_force(self):
        h = self.team(cuts=True, sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        research = h.research

        def waits(*args, **kw):  # C0 waited until this search was over, and then asks for a correction
            run.set_pending(f"formulation v{run.reviewed.version}", "C0", run.st["formulator"])
            run.st["formulation"]["c0"] = HOLD
            h.reviews["review_formulation"] = [REVISE]
            return research(*args, **kw)

        before = h.st["formulation"]["version"]
        with mock.patch.object(a4, "research", side_effect=waits):
            run.improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual((run.reviewed.version, h.st["formulation"]["version"]), (before + 1, before + 1))
        self.assertEqual((h.st["formulation"]["c0"], h.st["pending"]), (PASS, {}))
        self.assertIn("gpt-m1-h(opus)", h.nominees)

    def test_a_formulation_another_model_wrote_is_nobodys(self):
        h = self.team()

        def respond(role, messages, model):  # GPT answers what Opus was asked as A1
            swapped = role == "a1" and model == OPUS
            return ("ok", {"answered_model": ASTRA}) if swapped else h.respond(role, messages, model)

        llm.set_responder(respond)
        h.launch()
        h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.st["formulator"], "gpt")
        self.assertFalse((h.run_dir / combined.TEAM / "a1/proposal-opus.json").exists())
        binding = json.loads(next((h.run_dir / combined.TEAM / "reviews").glob("C0-*.binding.json")).read_text())
        self.assertEqual((binding["author_models_used"], binding["reviewer_models_used"]), ([ASTRA], [OPUS]))

    def test_a_first_run_that_c1_holds_is_no_baseline(self):
        h = self.team()
        h.reviews["review_first_run"] = [HOLD] * 30
        record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.ledger().rows(), [])
        self.assertIsNone(record["decision"]["released"])

    def test_a_waiting_draft_costs_no_review_once_c0_refuses(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.prepare_inputs()
        cand = Candidate(solver=tagged("gpt-x"), origin="A2", method="m1")
        run.store(cand)
        run.set_pending(cand.id, "C2", "opus")
        run.set_pending(f"formulation v{run.reviewed.version}", "C0", "opus")
        (h.run_dir / combined.TEAM / team.APPROVED).unlink()  # it was never approved
        run.st["formulation"]["c0"] = HOLD
        h.reviews["review_formulation"] = [HOLD]
        self.assertFalse(run.reviewers_back())
        self.assertEqual(run.pending, {})
        self.assertFalse([e for e in run.st["history"] if e["stage"] in ("C1", "C2")])

    def test_a_first_draft_whose_c1_waited_still_passes_c1(self):
        h = self.team()

        def provider(role, side):
            if role == "a2:build":
                h.gone = {combined.opposite(side)}

        def back(run, what, longest=None):
            self.assertEqual({r["checkpoint"] for r in run.pending.values()}, {"C1"})
            h.gone, h.on_call = set(), lambda role, side: None
            for side in config.SIDES:
                run.cast.answered(side)

        h.on_call = provider
        h.launch()
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual([e["stage"] for e in h.st["history"] if e.get("decision") == PASS][:3], ["C0", "C1", "C2"])
        self.assertTrue(h.st["baseline"])

    def test_no_search_and_no_other_method_starts_on_a_refused_formulation(self):
        h = self.team(sets=["combined.independent=false"])
        h.seed_incumbent("inc")
        h.reviews["review_formulation"] = [HOLD] * 30
        h.launch()
        with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
            h.coordinator().baseline_phase()
            self.assertEqual(tag_of(h.text(h.st["baseline"])), "inc")  # approved before: it stands
            run = h.coordinator()
            run.improve_phase()
        self.assertEqual((h.errors(), h.wrote), ([], []))
        self.assertIsNone(run.next_method([]))
        self.assertTrue(any("C0" in why for why in h.st["unresolved"]), h.st["unresolved"])


class ComponentTests(Base):
    """What a solver is built from passed its own checkpoint, and beats its parts (review finding 02)."""

    def cuts(self, scores: dict, c3=(), h_blocked=(), c0=()):
        """`c0`: a C0 that waited is asked at H's hand-off, and answers this."""
        h = self.team(cuts=True, sets=["combined.search_phases=1"])
        evaluate, review = h.evaluate, h.reviewer("review_candidate")
        self.asked = []

        def kind(source):
            improved, cuts = "-h(opus)" in tag_of(source), "# cuts by" in source
            return "HC" if improved and cuts else "H" if improved else "C" if cuts else "B"

        def scored(source, cases, **kw):
            report = evaluate(source, cases, **kw)
            value = scores.get(kind(source), 10.0)
            return type(report)([replace(r, objective=value, claimed=value) if r.ok else r for r in report.results])

        def judge(*args, **kw):
            what = kind(args[3].solver + (args[3].strengthening or ""))
            self.asked.append((kw["checkpoint"], what))
            return replace(review(*args, **kw), decision=REVISE if what in c3 else PASS)

        left, hand_off = list(c0), team.Team.hand_off

        def handed(run, cand):
            if left:
                run.set_pending(f"formulation v{run.reviewed.version}", "C0", run.st["formulator"])
                run.st["formulation"]["c0"], h.reviews["review_formulation"] = HOLD, [left.pop(0)]
            return hand_off(run, cand)

        with mock.patch.object(engine, "evaluate", side_effect=scored), \
                mock.patch.object(team.Team, "hand_off", autospec=True, side_effect=handed), \
                mock.patch.object(a5, "review_candidate", side_effect=judge):
            h.launch()
            h.phases()
        self.assertEqual(h.errors(), [])
        return h

    def test_cuts_wait_for_a_part_whose_formulation_c0_corrected(self):
        h = self.cuts({"HC": 13.0}, c0=[REVISE])
        self.assertEqual(self.asked, [("C3", "H"), ("C3", "H"), ("C4", "HC")])  # H again, on the corrected version
        self.assertIn("HC", [n["variant"] for n in h.st["paired"]["nominees"]])

    def test_a_vetoed_improvement_is_nobodys_parent(self):
        for scores in ({"H": 14.0, "C": 11.0, "HC": 13.0}, {"H": 13.0, "C": 11.0, "HC": 14.0}):
            with self.subTest(scores):
                h = self.cuts(scores, c3=("H",))
                for n in h.st["paired"]["nominees"]:
                    self.assertNotIn("-h(opus)", h.text(n))
                self.assertFalse([c for c in h.ledger().rows() if c.checkpoint == "handoff"])
                self.assertEqual(self.asked.count(("C3", "H")), 1)  # the veto stays with the bytes

    def test_cuts_on_an_improvement_need_c3_and_c4(self):
        h = self.cuts({"H": 11.0, "C": 11.5, "HC": 13.0})
        best = next(n for n in h.st["paired"]["nominees"] if n["variant"] == "HC")
        self.assertEqual([c.checkpoint for c in h.ledger().coverage(best["sha256"]).chain], ["C2", "C3", "C4"])

    def test_a_combination_weaker_than_a_part_is_not_nominated(self):
        for scores, best in (({"H": 14.0, "C": 11.0, "HC": 13.0}, "H"), ({"H": 11.0, "C": 14.0, "HC": 13.0}, "C")):
            with self.subTest(best):
                h = self.cuts(scores)
                self.assertEqual({n["variant"] for n in h.st["paired"]["nominees"]}, {best, "B"})
                self.assertNotIn(("C4", "HC"), self.asked)

    def test_a_weaker_combination_does_not_replace_a_vetoed_part(self):
        self.cuts({"H": 11.0, "C": 14.0, "HC": 13.0}, c3=("C",))
        self.assertNotIn(("C4", "HC"), self.asked)
        self.assertIn(("C3", "H"), self.asked)


class FailureTests(Base):
    """The failure scenarios of the architecture's acceptance test, on the team's side."""

    def test_a_stall_moves_the_work_to_the_other_writer_who_never_builds_on_the_failed_draft(self):
        h = self.team()
        for tag in ("gpt-m1", "gpt-m1-r(gpt)"):
            h.blocked[tag] = {h.problem.public[0].name}
        h.blocked["opus-m1"] = set()
        h.reviews["review_first_run"] = [REVISE, REVISE]
        h.launch()
        h.coordinator().baseline_phase()
        self.assertEqual(h.wrote[:3], [("build", "gpt", "m1"), ("repair", "gpt", "gpt-m1"), ("build", "opus", "m1")])
        chain = h.ledger().rows()
        self.assertEqual([(c.writer, c.parents) for c in chain], [("opus", ())])
        self.assertEqual(tag_of(h.text(h.st["baseline"])), "opus-m1-r(opus)")

    def test_a_repair_that_stalls_restarts_from_the_last_accepted_version(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        h.defeats = ["gpt-m1"]
        h.values = {"gpt-m1": 10.0}
        run = h.coordinator()
        h.reviews["review_baseline"] = [REVISE]
        run.improve_phase()
        self.assertEqual(h.errors(), [])
        repairs = [w for w in h.wrote if w[0] == "repair"]
        self.assertTrue(repairs)
        self.assertTrue(all(w[2] in ("gpt-m1", "gpt-m1-r(gpt)", "gpt-m1-r(opus)") for w in repairs), repairs)
        for change in h.ledger().rows()[1:]:  # no failed draft is anybody's parent
            self.assertTrue(set(change.parents) <= {c.result for c in h.ledger().rows()})

    def test_a_stale_merge_is_checked_on_the_new_list_before_it_is_accepted(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        evolve = h.evolve

        def late(*args, **kw):  # a new required case arrives while A3 works; its result fails it
            found = evolve(*args, **kw)
            h.block(run, run.required_list, "gpt-m1-h(opus)")
            return found

        with mock.patch.object(a3, "evolve", side_effect=late):
            run.improve_phase()
        self.assertEqual(h.errors(), [])
        board = run.cast.queue.board().entries.values()
        self.assertTrue([e for e in board if e.status == tasks.STALE and e.replaced_by])
        self.assertNotIn("gpt-m1-h(opus)", h.nominees)
        self.assertFalse(h.ledger().coverage(sha_of(Candidate(solver=tagged("gpt-m1-h(opus)"), origin="A3"))).ok)

    def test_a_counterexample_a_reviewer_reproduced_binds_the_whole_portfolio_and_the_final_step(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        case = h.witness("a5-found")
        h.blocked = {"gpt-m1-h(opus)": set(), "gpt-m1": {case.name}}  # the baseline fails it, the improvement does not
        inner = h.reviewer("review_candidate")

        def reproduces(*args, **kw):
            return replace(inner(*args, **kw), evidence={"regression_cases": [case.to_dict()]})

        with mock.patch.object(a5, "review_candidate", side_effect=reproduces):
            record = h.run()
        self.assertEqual(h.errors(), [])
        self.assertNotIn("gpt-m1", h.nominees)
        self.assertIn("gpt-m1-h(opus)", h.nominees)
        self.assertEqual(record["evidence"]["required_regressions"]["count"], 1)
        self.assertEqual(tag_of(h.text(h.nominees["gpt-m1-h(opus)"])), "gpt-m1-h(opus)")

    def test_a_damaged_required_list_holds_every_nominee(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        h.block(run, run.required_list)
        run.improve_phase()
        path = h.run_dir / combined.TEAM / "required.json"
        path.write_text(path.read_text().replace("late", "lost"))
        record = h.finalize()
        self.assertEqual(record["shortlist"], [])
        self.assertIsNone(h.view()["incumbent"])

    def test_a_search_goes_on_from_an_accepted_baseline_that_a_required_case_defeats(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        h.block(run, run.required_list, *(f"{side}-{m}" for side in config.SIDES for m in ("m1", "m2")))
        run.improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertTrue([w for w in h.wrote if w[0] == "evolve"])
        self.assertEqual({w[2] for w in h.wrote if w[0] == "build"}, {"m1", "m2"})
        self.assertEqual(h.nominees, {})  # nothing that fails the list is ever nominated
        self.assertFalse(any("no search starts" in u for u in h.st["unresolved"]))

    def test_nothing_is_searched_without_an_accepted_program(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        with mock.patch.object(run, "covered", return_value=False):
            self.assertIsNone(run.defeated_start())
        with mock.patch.object(run, "strongest", return_value=None), \
                mock.patch.object(run, "defeated_start", return_value=None):
            run.improve_phase()
        self.assertEqual([w for w in h.wrote if w[0] == "evolve"], [])
        self.assertTrue(any("no search starts" in u for u in h.st["unresolved"]))

    def test_a_different_method_takes_the_place_of_a_baseline_nobody_can_repair(self):
        h = self.team(sets=["budget.repair_switches=0", "combined.search_phases=1"])
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        h.block(run, run.required_list, "gpt-m1", "opus-m1")
        run.improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertTrue(h.st["baseline"]["method"] == "m2")
        self.assertTrue([w for w in h.wrote if w[0] == "evolve"])
        self.assertTrue(all("m2" in w[2] for w in h.wrote if w[0] == "evolve"), h.wrote)

    def test_a_draft_without_its_review_can_be_a_fallback_but_never_the_incumbent(self):
        h = self.team()
        h.launch()

        def provider(role, side):
            if role == "a2:build":
                h.gone.add("opus")

        def until_the_deadline(run, what, longest=None):
            run.ctx.budget.deadline = time.time() - 1
            raise BudgetExceeded(what)

        h.on_call = provider
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=until_the_deadline):
            h.coordinator().baseline_phase()
            h.coordinator().improve_phase()
        self.assertEqual(h.nominees, {})
        h.gone, h.on_call = set(), lambda role, side: None
        record = h.finalize()
        self.assertIsNone(record["decision"]["released"])
        self.assertIsNone(h.view()["incumbent"])
        chosen = (record.get("fallback") or {}).get("sha256")
        self.assertEqual(h.view()["fallback"], chosen)
        for sha in filter(None, [chosen]):
            self.assertNotIn(registry.review_status(h.base, registry.key_of(h.problem, h.base), sha),
                             (registry.INDEPENDENT, changes.STATUS_CROSS))

    def test_a_result_whose_parent_is_gone_is_refused(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        run.sides = {"a3": "opus", "a4": "gpt"}
        base = run.candidate(run.st["baseline"])
        with mock.patch.object(run, "standing", return_value=False), self.assertRaises(tasks.Stale):
            run.author("a3", lambda job, start: h.evolve(h.problem, start, None, [], {}, job, out_dir=".",
                                                         iterations=1), start=base, purpose="search")

    def test_an_unreviewed_edit_is_no_candidate(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        edit = Candidate(solver=tagged("edited"), origin="A3", parent=run.st["baseline"]["id"])
        held = run.settle(edit, "C3")
        self.assertEqual(held.decision, HOLD)
        self.assertIn("nobody is recorded as its writer", held.findings[0].observation)
        run.improve_phase()  # and slipped into the closed shortlist, the final step holds it
        state = h.st
        entry = dict(run.entry(edit, line="x", variant="H", sha256=run.sha_of(edit), review_status="cross-reviewed"),
                     review_record=state["paired"]["nominees"][0]["review_record"])
        state["paired"]["nominees"].append(entry)
        coordinator.save_state(h.run_dir / combined.TEAM, state)
        record = h.finalize()
        why = next(row["why"] for row in record["held"] if row["sha256"] == entry["sha256"])
        self.assertTrue(any("its changes are not covered" in w for w in why), why)

    def test_a_late_blocker_takes_a_nominee_out_and_its_parent_stays(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.defeats = ["gpt-m1-h(opus)"]
        h.launch()
        h.phases()
        self.assertEqual(h.errors(), [])
        self.assertIn("gpt-m1", h.nominees)
        self.assertNotIn("gpt-m1-h(opus)", h.nominees)
        self.assertTrue(all(n["required_version"] == 1 for n in h.nominees.values()))

    def test_a_defeated_baseline_is_repaired_before_any_search(self):
        h = self.team()
        h.defeats = ["gpt-m1"]
        h.launch()
        h.coordinator().baseline_phase()
        with mock.patch.dict(h.blocked):
            run = h.coordinator()
            block = h.block

            def only_the_baseline(run_, required, prefix):
                case = block(run_, required, prefix)
                h.blocked["gpt-m1-r"] = set()
                return case

            with mock.patch.object(h, "block", side_effect=only_the_baseline):
                run.improve_phase()
        self.assertEqual(h.errors(), [])
        kinds = [w[0] for w in h.wrote]
        self.assertLess(kinds.index("repair"), kinds.index("evolve"))
        self.assertTrue(h.st["baseline"]["id"] != Candidate(solver=tagged("gpt-m1"), origin="A2").id)
        self.assertNotIn("gpt-m1", h.nominees)

    def test_an_outage_hands_writing_over_and_nobody_reviews_their_own_change(self):
        h = self.team()
        out = []

        def provider(role, side):  # GPT goes out at its first build and is back for its first review
            if side == "gpt" and role == "a2:build":
                out.append(role)
                h.gone = {"gpt"}
            elif h.wrote:
                h.gone = set()

        h.on_call = provider
        h.launch()
        with mock.patch.object(tasks, "OUTAGE_S", 0.4), mock.patch.object(team, "POLL_S", 0.1):
            h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertTrue(out)
        self.assertEqual(h.wrote[0], ("build", "opus", "m1"))
        self.assertEqual(tag_of(h.text(h.st["baseline"])), "opus-m1")
        for change in h.ledger().rows():
            self.assertFalse(set(change.writer_models) & set(change.reviewer_models))

    def test_a_reviewer_that_never_returns_leaves_the_draft_held(self):
        h = self.team(sets=["combined.pending_reviews=1"])
        h.launch()
        run = h.coordinator()

        def provider(role, side):
            if role == "a2:build":
                h.gone.add("opus")

        def until_the_deadline(what):
            run.ctx.budget.deadline = time.time() - 1
            return pause(what)

        h.on_call, pause = provider, run.pause
        with mock.patch.object(run, "pause", side_effect=until_the_deadline) as waited:
            run.baseline_phase()
        self.assertTrue(waited.called)
        self.assertIsNone(h.st.get("baseline"))
        self.assertEqual(h.ledger().rows(), [])
        self.assertTrue(h.st["pending"])

    def test_a_short_outage_of_both_providers_does_not_end_the_phase(self):
        h = self.team()
        h.gone = {"opus", "gpt"}
        waits = []

        def back(run, what, longest=None):
            waits.append(what)
            h.gone = set()
            for side in config.SIDES:
                run.cast.answered(side)

        h.launch()
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().baseline_phase()
        self.assertTrue(waits)
        self.assertEqual(h.errors(), [])
        self.assertIsNotNone(h.st["baseline"])

    def test_c0_is_asked_again_when_its_reviewer_is_back(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.set_reviewed(formulation(1), Review("C0", HOLD, "formulation v1"))
        run.set_pending("formulation v1", "C0", "opus")
        run.st["formulator"] = "opus"
        run.save()
        run.baseline_phase()
        self.assertEqual(h.st["formulation"]["c0"], PASS)
        self.assertEqual(h.st["pending"], {})

    def test_a_draft_that_waited_is_reviewed_for_the_purpose_it_was_written_for(self):
        for purpose in ("alternative", "repair"):
            with self.subTest(purpose):
                h = self.team()
                h.values = {"gpt-m1": 10.0, "gpt-m2": 12.0}
                h.launch()
                h.coordinator().baseline_phase()
                run = h.coordinator()
                run.prepare_inputs()
                run.lines = {}
                method = run.reviewed.methods[1]
                with run.avoiding(("opus",)):
                    cand = run.author("a2", lambda job, _start, m=method: h.build(h.problem, run.reviewed, m, job))
                run.pending[cand.id] = {"checkpoint": "C2", "reviewer": "opus", "purpose": purpose}
                if purpose == "repair":  # the baseline is defeated: the draft takes its place
                    h.block(run, run.required_list, "gpt-m1")
                    team_evidence.recheck(run, run.required_list, {"B": run.candidate(run.st["baseline"])})
                self.assertEqual(run.reviewers_back(), purpose == "repair")
                self.assertTrue(run.covered(run.sha_of(cand)))
                self.assertEqual(run.pending, {})
                if purpose == "repair":
                    self.assertEqual(run.st["baseline"]["id"], cand.id)
                else:
                    self.assertNotEqual(run.st["baseline"]["id"], cand.id)
                    self.assertEqual(run.lines["fresh"]["nominee"]["id"], cand.id)

    def test_an_outage_ends_a_search_with_what_it_found(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        run.sides = {"a3": "opus", "a4": "gpt"}
        base = run.candidate(run.st["baseline"])

        def out(job, start):
            run.cast.outage("opus", time.time() + 60)
            raise llm.LLMError("no answer")

        with self.assertRaises(BudgetExceeded):  # what a3_rounds keeps its earlier rounds on
            run.author("a3", out, start=base, purpose="search")
        with self.assertRaises(BudgetExceeded):
            run.author("a3", out, start=base, purpose="search")
        self.assertEqual([e.status for e in run.cast.queue.board().entries.values()
                          if e.status in (tasks.OPEN, tasks.RUNNING) and e.task.role != "a3"], [])

    def test_finished_work_is_committed_for_its_writer_while_providers_are_out(self):
        h = self.team()
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()

        def work(job, _start):
            h.block(run, run.required_list)
            for side in config.SIDES:
                run.cast.outage(side, time.time() + 60)
            return Candidate(solver=tagged("late"), origin="A2", method="m1")

        with mock.patch.object(run, "pause", side_effect=AssertionError("it waited")):
            out, job = run.write("a2", work, side="opus", start=None, purpose="build", fixed=False)
        last = list(run.cast.queue.board().entries.values())[-1]
        self.assertEqual((last.status, last.task.writer, last.task.required_version), (tasks.DONE, "opus", 1))
        self.assertEqual(run.drafts[out.id]["writer"], "opus")

    def test_an_outage_never_refuses_a_recorded_seed(self):
        h = self.team(sets=["combined.independent=false"])
        h.seed_incumbent("inc")
        asked = []

        def provider(role, side):
            if role == changes.ROLE and not asked:
                asked.append(side)
                h.gone = {side}
            elif role != changes.ROLE:
                h.gone = set()

        def back(run, what, longest=None):
            h.gone = set()
            for side in config.SIDES:
                run.cast.answered(side)

        h.on_call = provider
        h.launch()
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().baseline_phase()
        self.assertTrue(asked)
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.st.get("refused_seeds", []), [])
        self.assertEqual(tag_of(h.text(h.st["baseline"])), "inc")

    def test_different_objections_are_no_repeated_failure(self):
        def said(*what):
            return Review("C2", REVISE, "x", findings=[
                Finding(observation=w, owner="A2", confirmed=False) for w in what])

        sign = team.Team.signature
        self.assertNotEqual(sign(None, said("the merge drops a cut")), sign(None, said("no time check")))
        self.assertEqual(sign(None, said("no time check")), sign(None, said("no time check")))

    def test_a_substituted_reviewer_approves_nothing(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.prepare_inputs()  # C0 was Opus's own
        h.model.answered = {OPUS: "claude-haiku-5"}
        run.baseline_phase()
        self.assertEqual({w[1] for w in h.wrote}, {"gpt", "opus"})  # GPT's build has no review by Opus
        self.assertEqual(h.ledger().rows(), [])
        self.assertIsNone(h.st.get("baseline"))
        self.assertEqual([e for e in h.st["history"] if e["stage"] == "fallback"], [])  # the final step's alone

    def test_a_defective_pair_of_verifiers_holds_the_problem(self):
        h = self.team()
        h.holds = {VO: None, VG: None}
        h.launch()
        h.coordinator().baseline_phase()
        self.assertEqual(h.wrote, [w for w in h.wrote if w[0] != "build"])
        self.assertTrue(any("verifier defect" in u for u in h.st["unresolved"]))

    def test_no_validation_case_or_private_name_reaches_a_writer(self):
        h = self.team(cuts=True)
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.run()
        self.assertNotIn(VALIDATION, h.kinds)
        for path in (h.run_dir / combined.TEAM / "solutions").rglob("*.json"):
            for row in json.loads(path.read_text()).get("results") or []:
                self.assertNotIn(row["kind"], (VALIDATION, "adversarial_validation"))
        sealed = {c.name for c in h.kit.stress}
        for role, _model, text in h.model.asked:
            if not role.startswith("a5"):
                self.assertFalse(any(name in text for name in sealed), role)
        self.assertFalse((h.run_dir / combined.TEAM / "a5_private").exists())

    def test_a_claimed_status_the_changes_do_not_support_is_held(self):
        h = self.team()
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.phases()
        state = h.st
        entry = next(n for n in state["paired"]["nominees"] if n["review_status"] == changes.STATUS_CROSS)
        entry["review_status"] = registry.INDEPENDENT
        coordinator.save_state(h.run_dir / combined.TEAM, state)
        record = h.finalize()
        why = next(row["why"] for row in record["held"] if row["sha256"] == entry["sha256"])
        self.assertTrue(any("claims to be independent" in w for w in why), why)


class RuleTests(Base):
    """Each rule of the coordinator on its own, after a baseline phase (GPT's gpt-m1 is the accepted baseline)."""

    def ready(self, **kw):
        h = self.team(**kw)
        h.launch()
        h.coordinator().baseline_phase()
        run = h.coordinator()
        run.prepare_inputs()
        run.lines, run.sides = {}, {"a3": "opus", "a4": "gpt"}
        return h, run

    def draft(self, h, run, tag: str, *, side: str = "gpt", start: str = "baseline") -> Candidate:
        """A program `side` wrote from the baseline (or from nothing), not accepted."""
        parent = run.candidate(run.st["baseline"]) if start == "baseline" else None

        def work(job, base):
            job.ask("a2:repair", [{"role": "user", "content": "write"}])
            return Candidate(solver=tagged(tag), origin="A2", method="m1", parent=base.id if base else None)

        with run.avoiding((combined.opposite(side),)):
            return run.author("a2", work, start=parent)

    def nominee(self, h, run, tag: str, gain: float = 0.5) -> dict:
        cand = self.draft(h, run, tag, side="opus")
        self.assertIsNone(run.settle(cand, "C3"))
        entry = run.entry(cand, line=tag, variant="H", sha256=run.sha_of(cand), review_record="",
                          development={"gain": gain})
        run.lines[tag] = {"tag": tag, "parent": None, "nominee": entry}
        return entry

    def losing(self, h, tag: str):
        """The measurement of `tag` on required cases is lost (a checker error)."""
        def evaluate(source, cases, **kw):
            report = h.evaluate(source, cases, **kw)
            if tag_of(source).startswith(tag):
                report.results = [replace(r, status="checker_error", objective=None) if r.kind == REGRESSION else r
                                  for r in report.results]
            return report
        return mock.patch.object(engine, "evaluate", side_effect=evaluate)

    # what counts
    def test_the_checks_of_an_accepted_program(self):
        h, run = self.ready()
        public = h.problem.public[0].name
        h.blocked["own"] = {public}
        self.assertEqual(run.verified(self.draft(h, run, "own"))[1].decision, REVISE)
        h.blocked["tiny"] = {"tiny-a"}
        self.assertEqual(run.verified(self.draft(h, run, "tiny"))[1].decision, REVISE)
        h.block(run, run.required_list, "required")
        self.assertEqual(run.verified(self.draft(h, run, "required"))[1].decision, REVISE)
        with self.losing(h, "lost"):
            self.assertEqual(run.verified(self.draft(h, run, "lost"))[1].decision, HOLD)
        found = h.witness("reproduced")  # by a reviewer: in the kit only
        h.blocked["found"] = {found.name}
        run.set_kit(replace(run.kit, regression=[*run.kit.regression, found]))
        self.assertEqual(run.verified(self.draft(h, run, "found"))[1].decision, REVISE)
        self.assertIsNone(run.verified(self.draft(h, run, "good"))[1])

    def test_a_list_that_moves_during_the_review_is_checked_before_acceptance(self):
        h, run = self.ready()
        cand, review = self.draft(h, run, "gpt-new"), run.change_review

        def moves(*args):
            out = review(*args)
            h.block(run, run.required_list, "gpt-new")
            return out

        with mock.patch.object(run, "change_review", side_effect=moves):
            self.assertEqual(run.settle(cand, "C2").decision, REVISE)
        self.assertFalse(run.covered(run.sha_of(cand)))

    def test_an_accepted_change_keeps_the_record_of_the_review_that_asked_for_it(self):
        h, run = self.ready()
        cand, run.last_record = self.draft(h, run, "gpt-new"), "C2-record"
        run.set_pending(f"formulation v{run.reviewed.version}", "C0", "opus")  # asked on the way
        self.assertEqual(run.accept_change(Review("C2", PASS, cand.id), cand, "C2").decision, PASS)
        self.assertEqual(run.last_record, "C2-record")

    def test_a_draft_is_no_baseline(self):
        h, run = self.ready()
        with self.assertRaises(changes.Refused):
            run.freeze(self.draft(h, run, "gpt-new"), Review("C2", PASS, "x"))

    def test_the_portfolio_holds_accepted_programs_that_pass(self):
        h, run = self.ready()
        good, bad = self.nominee(h, run, "good", 0.1), self.nominee(h, run, "bad", 0.9)
        draft = self.draft(h, run, "draft")
        run.lines["draft"] = {"nominee": run.entry(draft, variant="H", sha256=run.sha_of(draft))}
        self.assertEqual([e["id"] for e in run.entries()], [good["id"], bad["id"]])
        h.block(run, run.required_list, "bad")
        base = run.candidate(run.st["baseline"])
        team_evidence.recheck(run, run.required_list, {"B": base})
        self.assertEqual(run.strongest().id, base.id)  # neither nominee is measured on the new case
        with mock.patch.object(run, "check_incumbent_line") as control:
            run.defend()
        self.assertTrue(control.called)
        self.assertEqual([e["id"] for e in run.entries()], [good["id"]])
        self.assertTrue(run.required_list.complete(good["sha256"]))
        self.assertEqual(run.strongest().id, good["id"])

    def test_the_shortlist_is_checked_once_more_when_it_closes(self):
        h, run = self.ready()
        good, bad, lost = (self.nominee(h, run, t) for t in ("good", "bad", "lost"))
        found = h.witness("last")
        h.blocked["bad"] = {found.name}
        run.set_kit(replace(run.kit, regression=[*run.kit.regression, found]))
        with self.losing(h, "lost"):
            run.close_track()
        ids = [n["id"] for n in run.st["paired"]["nominees"]]
        self.assertIn(good["id"], ids)
        self.assertNotIn(bad["id"], ids)
        self.assertEqual(ids[-1], lost["id"])  # not measured, not failed: last, and the final step decides
        self.assertEqual([n["unmeasured"] for n in run.st["paired"]["nominees"]], [[], [], [found.name]])

    # handoffs
    def test_the_other_writer_gets_the_accepted_program_never_the_draft(self):
        h, run = self.ready()
        base, draft = run.st["baseline"]["id"], self.draft(h, run, "gpt-new")
        got = []
        with run.avoiding(("gpt",)):  # after a stall
            run.author("a2", lambda job, start: got.append((job.side, start.id)), start=draft)

        def out(job, start):  # after an outage
            got.append((job.side, start.id))
            if job.side == "gpt":
                run.cast.outage("gpt", time.time() + 60)
                raise llm.LLMError("no answer")

        run.author("a2", out, start=draft)
        self.assertEqual(got, [("opus", base), ("gpt", draft.id), ("opus", base)])

    def test_a_rebuild_starts_from_the_last_accepted_version(self):
        h, run = self.ready()
        report = h.evaluate("# TAG:gpt-bad", [], slug="", python="", checker=None)
        run.failure = (self.draft(h, run, "gpt-bad"), Review("C2", REVISE, "x"), report)
        run.build(run.reviewed.methods[0], how="rebuild")
        self.assertEqual(h.wrote[-1], ("repair", "opus", "gpt-m1"))

    def test_integration_extends_accepted_programs_step_by_step(self):
        h, run = self.ready()
        mine = self.draft(h, run, "gpt-new")
        module = Strengthening(code=f"# cuts by gpt\n{CUTS}", families=["F"], arguments={"F": "valid"})
        run.mathematics = run.drafts[mine.id]["calls"]
        cand, _why = run.integrate(mine, module)  # one writer, two changes: each is reviewed
        self.assertEqual(run.drafts[cand.id]["start"], mine.id)
        self.assertEqual(cand.parent, mine.id)
        run.author("a2", lambda job, start: None, start=mine, purpose="integrate")
        self.assertTrue(run.covered(run.sha_of(mine)))  # accepted before the integrating writer reads it

    def test_a_vetoed_body_is_not_handed_to_the_integrating_writer(self):
        h, run = self.ready()
        body = self.draft(h, run, "opus-body", side="opus")
        refuse = mock.patch.object(a5, "review_candidate", side_effect=lambda *a, **kw: Review("C3", REVISE, body.id))
        with refuse, self.assertRaises(team.NoParent):
            run.author("a2", lambda job, start: self.fail("it was handed over"), start=body, purpose="integrate")
        self.assertFalse(run.covered(run.sha_of(body)))
        with self.assertRaises(team.NoParent):  # the reviewer is not asked until it agrees
            run.author("a2", lambda job, start: self.fail("it was handed over"), start=body, purpose="integrate")

    def test_an_outage_during_integration_costs_that_variant_only(self):
        h, run = self.ready()

        def out(job, start):
            run.cast.outage("gpt", time.time() + 60)
            raise llm.LLMError("no answer")

        for _ in range(2):  # it goes out during the first; the second finds it out
            with self.assertRaises(llm.LLMError):  # the search's end would be a BudgetExceeded
                run.author("a2", out, start=run.candidate(run.st["baseline"]), purpose="integrate")

    # waiting for a reviewer
    def test_a_formulation_that_was_replaced_is_not_reviewed_again(self):
        h, run = self.ready()
        run.set_pending("formulation v0", "C0", "opus")
        before = len(h.model.asked)
        self.assertFalse(run.reviewers_back())
        self.assertEqual(len(h.model.asked), before)
        self.assertEqual(run.pending, {})

    def test_a_waiting_alternative_is_asked_for_until_its_reviewer_answers(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m2": 12.0, "opus-m2": 12.0, "gpt-m1-h": 9.0}
        h.launch()
        h.coordinator().baseline_phase()
        waits = []

        def provider(role, side):
            if role == "a2:build":
                h.gone = {combined.opposite(side)}

        def back(run, what, longest=None):  # the first two times the outage only seems over
            waits.append(what)
            if len(waits) > 2:
                h.gone = set()
            for side in config.SIDES:
                run.cast.answered(side)

        h.on_call = provider
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertGreater(len(waits), 2)
        self.assertIn("fresh", [n["line"] for n in h.st["paired"]["nominees"]])

    def test_an_outage_of_one_verifier_is_waited_for_when_both_are_needed(self):
        h = self.team()
        h.launch()
        run = h.coordinator()
        run.st["verifiers"] = {"out": ["gpt"]}
        held = ["defect", None, None]

        def back(what, longest=None):
            run.st["verifiers"] = {"out": []}

        with mock.patch.object(run, "held_verifiers", side_effect=lambda: held[0] and held.pop(0)), \
                mock.patch.object(run, "pause", side_effect=back) as waited:
            run.prepare_inputs()
        self.assertEqual(waited.call_count, 1)
        self.assertIsNotNone(run.reviewed)

    # seeds, repairs and stalls
    def test_an_incumbent_that_fails_a_current_check_is_no_baseline_as_it_is(self):
        h = self.team(sets=["combined.independent=false"])
        h.seed_incumbent("inc")
        h.launch()
        h.blocked = {"inc-r": set(), "inc": {h.kit.tiny[0].name}}
        h.reviews["review_baseline"] = [REVISE]
        with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
            h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertTrue(tag_of(h.text(h.st["baseline"])).startswith("inc-r"))

    def test_the_baseline_stands_on_the_bytes_that_were_measured(self):
        for loader in engine.LOADERS:
            with self.subTest(loader):
                h = self.team(sets=["combined.independent=false"])
                old = h.seed_incumbent("inc", loader=loader)
                h.launch()
                with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
                    h.coordinator().baseline_phase()
                run = h.coordinator()
                run.prepare_inputs()
                run.lines, run.sides = {}, {"a3": "opus", "a4": "gpt"}
                base = run.candidate(run.st["baseline"])
                h.block(run, run.required_list)  # an unrelated case: it passes
                run.defend()
                run = h.coordinator()  # a restart
                self.assertTrue(run.baseline_stands())
                self.assertEqual(run.strongest().id, base.id)
                run.sides = {"a3": "opus", "a4": "gpt"}
                run.reviewed = run._load_formulation()
                cand = self.draft(h, run, "opus-next", side="opus")
                self.assertEqual(run.drafts[cand.id]["base"], run.sha_of(base))
                self.assertIsNone(run.settle(cand, "C3"))
                self.assertEqual(run.ledger.coverage(run.sha_of(cand)).chain[0].result, old)
                h.block(run, run.required_list, "inc")
                team_evidence.recheck(run, run.required_list, {"B": base})
                self.assertFalse(run.baseline_stands())

    def test_a_recorded_seed_with_an_older_loader_can_be_the_baseline(self):
        h = self.team(sets=["combined.independent=false"])
        sha = h.seed_incumbent("inc", loader="legacy-1")
        key = registry.key_of(h.problem, h.base)
        registry.suspend(h.base, key, sha, why="test", witnesses=[], actor="test")
        h.launch()
        h.coordinator().baseline_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w for w in h.wrote if w[0] == "build"], [])
        run = h.coordinator()
        self.assertEqual(tag_of(run.candidate(run.st["baseline"]).solver), "inc")
        run.improve_phase()
        self.assertIn("inc", h.nominees)

    def test_discovery_prioritizes_an_untried_family_before_another_similar_attempt(self):
        h, run = self.ready()
        run.st["baseline"] = None
        original = run.reviewed.methods[0]
        run.reviewed = replace(run.reviewed, methods=[
            replace(original, name="one", family="cp-sat", rank=1),
            replace(original, name="two", family="cp-sat", rank=2),
            replace(original, name="three", family="flow + constructive", rank=3)])
        self.assertEqual(run.next_method(["one"]).name, "three")
        self.assertEqual(run.next_method(["one", "three"]).name, "two")

    def test_two_methods_repeating_a_blocker_reopen_the_strategy_once_with_c0(self):
        h, run = self.ready()
        run.st["baseline"] = run.st["incumbent"] = None
        case = h.witness("reg")
        run.kit.regression.append(case)
        run.st["methods"]["tried"] = ["m1", "m2"]
        for name in ("m1", "m2"):
            lessons.record(run.ctx.run_dir, {"method": name, "sha256": name * 32, "failures": [
                {"case": case.name, "blocking": True, "input": run._input(case.path)[0], "class": "infeasible"}]})
        self.assertEqual(run.feasibility_trigger()["sources"], ["current run"])
        before = run.reviewed
        new = replace(before, version=before.version + 1, methods=[
            replace(before.methods[0], name="different", family="flow", rank=1)])
        with mock.patch.object(run, "revise", return_value=new) as revise, \
                mock.patch.object(run, "c0", return_value=(new, Review("C0", PASS, "reconsidered"))) as c0, \
                mock.patch.object(coordinator._Run, "try_feasibility_line", return_value=False) as repair:
            self.assertFalse(run.try_feasibility_line("after m2"))
            repair.assert_not_called()
            self.assertEqual(run.next_method(["m1", "m2"]).name, "different")
            self.assertTrue(run.st["strategy_reconsidered"]["accepted"])
            run.try_feasibility_line("after different")
            repair.assert_called_once()
            revise.assert_called_once()
            c0.assert_called_once_with(new)

    def test_a_different_method_differs_from_the_one_in_use(self):
        h, run = self.ready()
        methods = run.reviewed.methods
        base = replace(methods[0], family="cp-sat")
        for names, chosen in (((("m1", "cp-sat"), ("renamed", "cp-sat"), ("m2", "local-search")), "m2"),
                              ((("m1", "cp-sat"), ("other", "cp-sat")), "other"), ((("m1", "cp-sat"),), None)):
            run.reviewed = replace(run.reviewed, methods=[
                replace(base, name=n, family=f, rank=k) for k, (n, f) in enumerate(names, 1)])
            run.stage = "search-1-opus"
            found = run.next_method([])  # an adopted incumbent's method is in no list of tried ones
            self.assertEqual(found.name if found else None, chosen)

    def test_an_adopted_incumbent_is_not_built_again_as_the_alternative(self):
        h = self.team(sets=["combined.independent=false", "combined.search_phases=1"])
        h.seed_incumbent("inc")  # method m1
        h.values = {"inc": 10.0, "inc-h": 9.0}
        with mock.patch.object(registry, "review_status", return_value=registry.INDEPENDENT):
            h.launch()
            h.phases()
        self.assertEqual(h.errors(), [])
        self.assertEqual([w[2] for w in h.wrote if w[0] == "build"], ["m2"])

    def test_a_solver_of_unknown_authorship_is_no_seed(self):
        h, run = self.ready(sets=["combined.independent=false"])
        self.assertTrue(run.seed_permission(h.seed_incumbent("known"))[0])
        self.assertFalse(run.seed_permission(h.seed_incumbent("unknown", authors=()))[0])

    def test_a_stalled_repair_line_changes_its_writer(self):
        h, run = self.ready()
        h.blocked["gpt-bad"] = {h.problem.public[0].name}
        attempts = []
        for tag in ("gpt-bad1", "gpt-bad2"):
            cand = self.draft(h, run, tag)
            run.line_reports[cand.id] = h.evaluate(cand.solver, h.problem.public, slug="", python="", checker=None)
            attempts.append({"candidate": cand.id, "kept": False})
        seen = []
        with mock.patch.object(coordinator._Run, "feasibility_repair",
                               side_effect=lambda *a, **kw: seen.append(run.avoid)):
            run.feasibility_repair(None, None, [], {}, attempts=attempts[:1])
            run.feasibility_repair(None, None, [], {}, attempts=attempts)
        self.assertEqual(seen, [(), ("gpt",)])

    def test_a_lost_measurement_is_nobodys_failure(self):
        h, run = self.ready()
        report = h.evaluate("# TAG:x", h.problem.public, slug="", python="", checker=None)
        report.results = [replace(r, status="checker_error") for r in report.results]
        self.assertEqual(run.signature(report, Review("C2", HOLD, "x")), ())

    # budget
    def test_a_phase_leaves_calls_and_time_to_the_next(self):
        _h, run = self.ready()
        budget = run.ctx.budget
        used, total = budget.used.get("a3", 0), budget.calls["a3"]
        with run.phase_calls(2):
            self.assertEqual(budget.calls["a3"], used + (total - used + 1) // 2)
        self.assertEqual(budget.calls["a3"], total)
        plan = {"window_s": 30000.0, "search_min_s": 900.0}
        with mock.patch.object(coordinator._Run, "line_window", side_effect=lambda *a: dict(plan)):
            first, last = (run.line_window(f"search-{k}-opus", [], 1000.0, [])["window_s"] for k in (1, 2))
        self.assertEqual(last, 30000.0)
        self.assertTrue(900.0 < first < 15000.0, first)

    def test_a_defeated_baseline_opens_every_pool_to_its_repair(self):
        h, run = self.ready()
        self.assertTrue(run.cast.pools.summary()["feasible_baseline"])
        h.block(run, run.required_list, *(f"{s}-m1" for s in config.SIDES), *(f"{s}-m2" for s in config.SIDES))
        run.st.setdefault("paired", {})
        run.defend()
        self.assertFalse(run.cast.pools.summary()["feasible_baseline"])

    # holds
    def test_improvement_waits_for_sound_verifiers(self):
        h, _run = self.ready()
        for name in (VO, VG):
            h.verifier(name, None)
        h.coordinator().improve_phase()
        self.assertEqual([w for w in h.wrote if w[0] == "evolve"], [])
        self.assertTrue(any("verifier defect" in u for u in h.st["unresolved"]))

    def test_a_nominee_whose_review_waited_joins_the_portfolio(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.coordinator().baseline_phase()

        def provider(role, side):
            if role == "a3":
                h.gone = {"gpt"}

        def back(run, what, longest=None):
            h.gone = set()
            for side in config.SIDES:
                run.cast.answered(side)

        h.on_call = provider
        with mock.patch.object(team.Team, "pause", autospec=True, side_effect=back):
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertIn("gpt-m1-h(opus)", h.nominees)
        self.assertEqual(h.nominees["gpt-m1-h(opus)"]["why"], "its review was obtained later")

    def test_a_nominee_still_waits_for_its_review_after_a_restart(self):
        h = self.team(sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}
        h.launch()
        h.coordinator().baseline_phase()

        def provider(role, side):
            if role == "a3":
                h.gone = {"gpt"}

        h.on_call = provider
        with mock.patch.object(team.Team, "pause", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):  # killed while it waits
            h.coordinator().improve_phase()
        subject, = (s for s, row in h.st["pending"].items() if row["checkpoint"] == "C3")
        h.on_call, h.gone = (lambda role, side: None), set()
        h.coordinator().cast.answered("gpt")
        with mock.patch.object(tasks, "_PROCESS", "the next process"):
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertEqual(h.nominees["gpt-m1-h(opus)"]["id"], subject)
        self.assertEqual(h.nominees["gpt-m1-h(opus)"]["why"], "its review was obtained later")
        self.assertEqual(h.st["pending"], {})
        self.assertEqual(len([w for w in h.wrote if w[0] == "evolve"]), 1)
        named = [p.name for p in (h.run_dir / combined.TEAM).rglob("*") if p.is_file() and "waiting" in str(p)]
        self.assertEqual(named, [])  # the comparison holds sealed cases: evaluator's material

    def late_cuts(self, at: str = "C4", side: str = "opus", part: float = 10.0):
        """(run, HC's id) in a new process: a finished phase left GPT's cuts on Opus's draft H waiting for C4, because
        `side` went out at the review `at`, and it is back. By default H passed its own C3 first and is accepted, HC
        is not; with GPT out at C3 neither is. `part`: H's value (10: it gains nothing and is not nominated)."""
        h = self.team(cuts=True, sets=["combined.search_phases=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": part}
        evaluate = h.evaluate

        def with_cuts(source, cases, **kw):
            report = evaluate(source, cases, **kw)
            if "# cuts by" in source and "-h(opus)" in tag_of(source):
                report.results = [replace(r, objective=13.0, claimed=13.0) if r.ok else r for r in report.results]
            return report

        patcher = mock.patch.object(engine, "evaluate", side_effect=with_cuts)
        patcher.start()
        self.addCleanup(patcher.stop)
        h.launch()
        h.coordinator().baseline_phase()
        review = a5.review_candidate

        def out(*args, checkpoint="C3", **kw):
            if checkpoint == at:
                h.gone = {side}
                args[5].ask("a5:critique", [{"role": "user", "content": at}])
            return review(*args, checkpoint=checkpoint, **kw)

        with mock.patch.object(a5, "review_candidate", side_effect=out), \
                mock.patch.object(team.Team, "pause", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            h.coordinator().improve_phase()
        subject, = (s for s, row in h.st["pending"].items() if row["checkpoint"] == "C4")
        h.gone = set()
        h.coordinator().cast.answered(side)
        patcher = mock.patch.object(tasks, "_PROCESS", "the next process")
        patcher.start()
        self.addCleanup(patcher.stop)
        return h, subject

    def test_a_kill_during_the_change_review_after_a_late_pass_does_not_lose_the_nominee(self):
        h, subject = self.late_cuts()
        change, reviewed = changes.review_change, []

        def killed(run, parent, cand, **kw):
            reviewed.append(cand.id)
            if cand.id == subject:
                raise KeyboardInterrupt
            return change(run, parent, cand, **kw)

        with mock.patch.object(changes, "review_change", side_effect=killed), self.assertRaises(KeyboardInterrupt):
            h.coordinator().improve_phase()
        self.assertEqual(reviewed, [subject])  # H was accepted in the phase itself
        self.assertEqual(h.st["pending"][subject]["checkpoint"], "C4")
        with mock.patch.object(tasks, "_PROCESS", "a third process"):
            h.coordinator().improve_phase()
        self.assertEqual(h.errors(), [])
        self.assertIn(subject, [n["id"] for n in h.st["paired"]["nominees"]])
        self.assertEqual(h.st["pending"], {})

    def test_a_late_pass_whose_change_is_rejected_waits_no_longer(self):
        h, subject = self.late_cuts()
        with mock.patch.object(changes, "review_change", side_effect=lambda run, parent, cand, **kw: Review(
                "CR", REVISE, cand.id, findings=[Finding("no", "A2", severity="critical")])):
            h.coordinator().improve_phase()
        self.assertEqual((h.errors(), h.st["pending"]), ([], {}))
        self.assertNotIn(subject, [n["id"] for n in h.st["paired"]["nominees"]])

    def test_cuts_wait_with_the_part_whose_reviewer_is_out(self):
        for decision in (PASS, REVISE):
            with self.subTest(decision):
                h, subject = self.late_cuts("C3", "gpt")
                waits = {s: r["checkpoint"] for s, r in h.st["pending"].items() if r["checkpoint"] in ("C3", "C4")}
                self.assertEqual(waits, {subject: "C4"})  # H alone gained nothing: it does not wait itself
                h.reviews["review_candidate"] = [decision]  # H's own C3, asked first
                h.coordinator().improve_phase()
                self.assertEqual((h.errors(), h.st["pending"]), ([], {}))
                nominated = [n["id"] for n in h.st["paired"]["nominees"]]
                (self.assertIn if decision == PASS else self.assertNotIn)(subject, nominated)

    def test_a_part_that_passed_for_its_combination_is_not_asked_about_again(self):
        h, subject = self.late_cuts("C3", "gpt", part=11.0)  # H gains too: both wait
        part, = (s for s, r in h.st["pending"].items() if r["checkpoint"] == "C3")
        h.reviews["review_candidate"] = [PASS, REVISE, REVISE]  # H's C3, HC's C4, and one nobody asks for
        h.coordinator().improve_phase()
        self.assertEqual((h.errors(), h.st["pending"], len(h.st["vetoes"])), ([], {}, 1))
        self.assertEqual(h.reviews["review_candidate"], [REVISE])
        nominated = [n["id"] for n in h.st["paired"]["nominees"]]
        self.assertIn(part, nominated)
        self.assertNotIn(subject, nominated)

    def test_a_nominee_is_not_reviewed_a_second_time(self):
        h, run = self.ready()
        entry = self.nominee(h, run, "opus-h")
        run.lines["opus-h"]["variants"] = [{"variant": "H", "candidate": entry["id"]}]
        run.set_pending(entry["id"], "C3", "opus")  # its reviewer went out at the hand-off and came back
        run.keep_question(entry["id"], run.candidate(run.st["baseline"]), {}, None)
        h.reviews["review_candidate"] = [REVISE]
        before = len(h.model.asked)
        run.reviewers_back()
        self.assertEqual((run.pending, len(h.model.asked), run.st.get("vetoes", {})), ({}, before, {}))

    def test_an_unreadable_question_costs_its_nominee_only(self):
        h, subject = self.late_cuts()
        path = h.coordinator().question(subject)
        path.write_text(path.read_text()[:40])
        h.coordinator().improve_phase()
        self.assertEqual((h.errors(), h.st["pending"]), ([], {}))
        self.assertTrue(h.st["paired"]["closed"])
        self.assertTrue(any(subject in e.get("why", "") and "cannot be read" in e["why"] for e in h.st["history"]))

    def test_a_nominee_of_an_unfinished_phase_is_not_reviewed_apart_from_it(self):
        h, run = self.ready()
        cand = self.draft(h, run, "gpt-m1-x")
        run.set_pending(cand.id, "C3", "gpt")
        run.keep_question(cand.id, cand, {}, None)
        before = len(h.model.asked)
        run.reviewers_back()
        self.assertEqual((run.pending, len(h.model.asked)), ({}, before))


class FlowTests(Base):
    def test_a_phase_that_brings_nothing_opens_a_different_method_once(self):
        h = self.team()
        h.values = {"gpt-m1": 10.0, "gpt-m1-h": 9.0, "opus-m2": 12.0, "gpt-m2": 12.0, "opus-m2-h": 9.0, "gpt-m2-h": 9.0}
        h.launch()
        h.phases()
        self.assertEqual(h.errors(), [])
        builds = [w for w in h.wrote if w[0] == "build"]
        self.assertEqual([w[2] for w in builds][:2], ["m1", "m2"])
        fresh = next(n for n in h.st["paired"]["nominees"] if n["line"] == "fresh")
        self.assertGreater(fresh["development"]["gain"], 0)
        evolved = [w[2] for w in h.wrote if w[0] == "evolve"]
        self.assertTrue(evolved[-1].endswith("m2"), evolved)  # the next phase starts from the stronger method
        self.assertEqual(tag_of(h.text(h.st["baseline"])), "gpt-m1")  # the working baseline stayed
        pools = [json.loads(line) for line in (h.run_dir / combined.TEAM / "pools.jsonl").read_text().splitlines()]
        self.assertTrue(any(row.get("purpose") == "alternative" or row.get("pool") == "alternative" for row in pools))

    def test_a_solver_that_cannot_win_takes_no_place_of_one_that_can(self):
        h = self.team(sets=["combined.nominees=1", 'release.independent_review="require"'])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0}  # the better one is written by both
        h.launch()
        h.phases()
        self.assertEqual([n["review_status"] for n in h.nominees.values()], [registry.INDEPENDENT], h.nominees)
        self.assertEqual(h.st["paired"]["required_digest"], h.coordinator().required_list.digest)

    def test_the_fallback_reserve_is_taken_out_of_development_once(self):
        h = self.team()
        h.launch()  # no incumbent: the budget plan keeps the chain's reserve outside the team's window
        self.assertGreater(h.budget["plan"]["fallback_reserve_s"], 0)
        run = h.coordinator()
        run.dev_deadline()
        self.assertEqual(run.ctx.budget.deadline, h.budget["tracks_deadline"])

    def test_the_shortlist_is_capped_distinct_and_complete(self):
        h = self.team(sets=["combined.nominees=1"])
        h.values = {"gpt-m1": 10.0, "gpt-m1-h(opus)": 11.0, "gpt-m1-h(opus)-h(gpt)": 12.0}
        h.launch()
        h.phases()
        self.assertEqual(list(h.nominees), ["gpt-m1-h(opus)-h(gpt)"])
        self.assertTrue(h.st["paired"]["left_out"])


if __name__ == "__main__":
    unittest.main()
