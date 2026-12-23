"""Plan task 15 step 3, the dry paired pilot: one `fora.run --paired` launch (fora.paired.run_all) of three problems,
each a paired run of BOTH author directions, offline. Fake models (tests.test_paired.Paired: every agent answers
through the fake transport, so each call record names the model that answered), a fake clock, a scratch registry,
in-process coordinator phases and finalize, no Docker.

    starter/.venv/bin/python -B -m unittest tests.test_dry_pilot -v

The launch, in gang order (one problem at a time, both tracks side by side):

  pilot-new  no parent: no incumbent and no record to seed from; both tracks develop fresh solvers, the comparison
             adopts a first release under the no-incumbent rule, approved by the model opposite its authors.
  pilot-pin  a failed pin: the eligible incumbent fails a public case at its pin qualification and is suspended; the
             tracks develop fresh solvers only; the winner is published and the suspended bytes are measured as the
             non-competing reference, which flags the replacement as a quality regression (task 1 and 5's 5b).
  pilot-inc  an eligible incumbent and an archived entrant (an awaiting archived candidate the budget routes and the
             rotation reserves, task 9). The gpt-author track closes; then Ctrl+C kills the opus-author improve phase
             during its first A3 search and the launch stops; 40 minutes later the problem is resumed under the
             deadline declared at its start (task 1). In the common comparison one contender's first attempt has a
             checker error and a missing row: unknown, retried for every contender, never a failure (task 4). The
             winner's release approval is answered by another model than the one requested, a silent provider
             fallback: it costs independent approval, the release holds and the eligible incumbent stays (task 8).

Across the problems: a package built before the launch is stale after it (task 6's invalidation) and a fresh build
carries every decision as made; every decision held is held in every report.

Two gaps the pilot found, each with its own test below: a resume relaunched the phases of a track that had already
closed (ResumeKeepsClosedTracks), and paired.json kept no trace of the comparison's retries and unknown results
(RetryTrail).

Each scenario alone is covered end to end elsewhere: both directions and the control (test_paired
PairedAcceptanceTests, test_trust_review PairedDirectionTests), a first run without a parent (test_paired
FirstRunAndImportTests), a pin suspended at qualification (test_paired_budget ReferenceCostAndAvailability), an
archived entrant (test_paired_archived, test_paired_budget HistoricalRoutes and AdmissionAtFinalize), the deadline on
resume (test_run_sched PairedClockTests), the silent provider fallback (test_trust_review PairedBindingTests),
unknown checker results (test_checker_error_hold, test_select_evidence), stale packages (test_package_integrity) and
held decisions in every report (test_release_path HeldEverywhereTests). This pilot runs them together.
"""

import json
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, llm, paired, registry, submission, suites
from fora import problem as problem_loader
from fora import run as runner
from fora.agents import a5_checker as a5
from fora.types import ADV_VALIDATION, CHECKER_ERROR, HOLD, PASS, VALIDATION, Candidate
from tests.support import algo_python
from tests.test_paired import ASTRA, NAMES, OPUS, Paired, responder, tag_of, tagged
from tests.test_paired_archived import archive
from tests.test_paired_protocol import during_finalize
from tests.test_run_sched import data_with, fake_pin, paired_settings, temp_root
from tests.test_trust_review import reply

SOL = "gpt-6.2-sol"  # not in the pinned pair: answering for Astra, it is a silent provider fallback
NEW, PIN, INC = "pilot-new", "pilot-pin", "pilot-inc"
SLUGS = (NEW, PIN, INC)  # gang order: the problem the interrupt stops runs last
PAUSE_S = 40 * 60.0  # between the interrupt and the resume (fake clock)
PHASES = {"baseline": coordinator.baseline_phase, "improve": coordinator.improve_phase}


class Killed(BaseException):
    """SIGKILL of a coordinator process: nothing in it runs afterwards (no clock closed, no state saved)."""


class Clock:
    """time.time() for every module: the real clock plus an offset the test advances (a pause, a long phase)."""

    def __init__(self):
        self.real = time.time
        self.offset = 0.0

    def __call__(self) -> float:
        return self.real() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += float(seconds)


class Pilot(Paired):
    """tests.test_paired.Paired over several problems, launched by paired.run_all: each coordinator phase and each
    finalize runs in this process (fora.coordinator.build_context as a child process would), one at a time, with the
    agents of the harness. Solver tags carry the problem's slug. The track whose A3 search the interrupt kills starts
    its improve phase only after the other track's improve phase ended, so that one has closed by then."""

    def __init__(self, test: unittest.TestCase):
        super().__init__(test)
        self.data = data_with(self.tmp, list(SLUGS))
        self.problems = {s: problem_loader.load(self.data / "problems" / s) for s in SLUGS}
        self.clock = Clock()
        self.launches: list[dict] = []
        self.finalized: list[tuple[str, float]] = []
        self.kill: tuple[str, str] | None = None  # (slug, track) whose first A3 search is killed
        self.dead = False
        self.partial: str | None = None  # the slug whose comparison gets partial checker results on its first attempt
        self.partial_hits: list[dict] = []
        self.final_evals: list[dict] = []  # every evaluation of a finalize: slug, solver tag, keep folder
        self.releases: dict[str, object] = {}  # slug -> the C5 approval responder of its finalize
        self.cv = threading.Condition()
        self.serial = threading.Lock()  # one coordinator phase at a time
        self.done: set[tuple] = set()  # (slug, track, phase) of every phase process that ended
        real_load = coordinator.config.load
        real_end = coordinator._Run.end
        pilot = self

        def load(path=None, overrides=None, **kw):  # a child process of the launch reads this root's fora.toml
            settings = real_load(path, overrides, **kw)
            settings.root = pilot.tmp
            return settings

        def end(run):  # a killed process closes nothing
            if pilot.dead:
                return None
            return real_end(run)

        for patcher in (mock.patch("time.time", new=self.clock), mock.patch.object(coordinator.config, "load", load),
                        mock.patch.object(coordinator._Run, "end", end),
                        mock.patch.object(runner, "run_coordinator", self.coordinator_run),
                        mock.patch.object(paired, "_run_finalize_process", self.finalize_run),
                        mock.patch.object(runner, "_say", lambda *a, **k: None)):
            patcher.start()
            test.addCleanup(patcher.stop)
        test.addCleanup(runner.reset_interrupt)

    # --- the registry before the launch
    def incumbent(self, slug: str, tag: str) -> str:
        self.problem = self.problems[slug]
        return self.seed_incumbent(tag)

    def archived(self, slug: str, tag: str) -> str:
        self.problem = self.problems[slug]
        return archive(self, tag, authors=(ASTRA,))

    def key(self, slug: str) -> dict:
        return registry.key_of(self.problems[slug], self.base)

    def folder(self, slug: str) -> Path:
        return self.tmp / "runs" / slug / "P1"

    # --- the launch
    def launch(self, slugs, *, run_id: str | None = None) -> dict:
        return paired.run_all(list(slugs), root=self.tmp, settings=self.base, python=algo_python(), data=str(self.data),
                              sets=self.sets, concurrency=2, stamp="P1", run_id=run_id)

    def coordinator_run(self, slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
        """fora.run.run_coordinator: one coordinator process (fora.coordinator.main) for one phase of one track."""
        track = run_id.split("/")[1]
        if self.kill == (slug, track) and phase == "improve":
            other = (slug, next(n for n in NAMES if n != track), "improve")
            with self.cv:
                until = time.monotonic() + 300.0
                while other not in self.done:
                    if time.monotonic() > until:
                        raise AssertionError(f"{other} never ended")
                    self.cv.wait(0.05)
        with self.serial:
            return self.one_phase(slug, track, phase, run_id=run_id, python=python, data=data, sets=sets, out=out)

    def one_phase(self, slug, track, phase, *, run_id, python, data, sets, out) -> int:
        try:
            if runner.interrupted():  # fora.run.launch: nothing starts after an interrupt
                runner._mark_interrupted(Path(out).parent, phase, None)
                raise runner.Interrupted(f"[{slug}] {phase} phase not started: fora.run was interrupted")
            problem, ctx = coordinator.build_context(slug, phase, run_id=run_id, data=data, python=python, sets=sets)
            ctx.log = lambda m: None
            ctx.memory = mock.MagicMock()
            now = time.time()
            self.launches.append({"slug": slug, "track": track, "phase": phase, "now": now,
                                  "deadline_at": float(next(s.split("=", 1)[1] for s in sets
                                                            if s.startswith("run.deadline_at="))),
                                  "deadline": ctx.budget.deadline, "remaining_s": ctx.budget.deadline - now,
                                  "clock": dict(coordinator.load_state(ctx.run_dir).get("clock") or {}),
                                  "status_before": (coordinator.load_state(ctx.run_dir) or {}).get("status")})
            try:
                PHASES[phase](problem, ctx)
            except Killed:
                self.dead = False  # the process is gone: its state.json stays as the last save left it
                runner._mark_interrupted(Path(out).parent, phase, time.time() - now)
                raise runner.Interrupted(f"[{slug}] {phase} phase stopped")
            return 0
        finally:
            with self.cv:
                self.done.add((slug, track, phase))
                self.cv.notify_all()

    def finalize_run(self, slug, run_id, *, root, python, data, sets, out, timeout=None):
        """fora.paired._run_finalize_process: the paired finalize of one problem (fora.paired main)."""
        problem = problem_loader.load(coordinator.problem_dir(Path(data), slug))
        self.finalized.append((slug, time.time()))
        llm.set_responder(responder(release=self.releases.get(slug)))
        try:
            paired.finalize(problem, Path(root) / "runs" / slug / run_id, python=python, sets=sets,
                            log=lambda m: None, root=Path(root))
        finally:
            llm.set_responder(responder())
        return 0

    # --- agents
    def build(self, problem, f, m, ctx, gate=()):
        ctx.ask("a2:build", [{"role": "user", "content": "build"}])
        self.count += 1
        self.order.append(("build", ctx.run_dir.name, m.name, problem.slug))
        return Candidate(solver=tagged(f"{problem.slug}-{ctx.run_dir.name}-{m.name}"), origin="A2", method=m.name,
                         formulation_version=f.version)

    def evolve(self, problem, baseline, f, train, refs, ctx, **kw):
        if self.kill == (problem.slug, ctx.run_dir.name):  # Ctrl+C: fora.run kills every coordinator (SIGKILL)
            self.kill = None
            self.dead = True
            runner.interrupt()
            raise Killed(f"{problem.slug} {ctx.run_dir.name}: killed during A3")
        return super().evolve(problem, baseline, f, train, refs, ctx, **kw)

    def evaluate(self, source, cases, *, slug, python, checker, workers=2, keep=None, deadline=None):
        report = super().evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)
        where = str(keep or "")
        if f"/{paired.FINAL}/" in where:
            self.final_evals.append({"slug": slug, "tag": tag_of(source), "where": where})
        scored = [r for r in report.results if r.kind in (VALIDATION, ADV_VALIDATION)]
        if self.partial == slug and "/final/runs/" in where and "retry" not in where and len(scored) >= 2 \
                and not self.partial_hits:
            erred, lost = scored[0], scored[1]  # the checker crashed on one answer; another row never came back
            report.results = [replace(r, status=CHECKER_ERROR, message="checker crashed", objective=None, checked=False)
                              if r is erred else r for r in report.results if r is not lost]
            self.partial_hits.append({"where": where, "tag": tag_of(source), "checker_error": erred.case,
                                      "missing": lost.case})
        return report


def calls(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(Path(folder).rglob("calls*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return rows


def binding(folder: Path, checkpoint: str) -> dict:
    found = sorted((Path(folder) / "reviews").glob(f"{checkpoint}-*.binding.json"))
    assert len(found) == 1, found
    return json.loads(found[0].read_text())


class DryPairedPilot(unittest.TestCase):
    """The pilot launch and its resume, then every record it left (see the module docstring)."""

    def test_one_launch_of_three_problems_in_both_directions(self):
        h = Pilot(self)
        # --- the registry before the launch. pilot-new: nothing recorded (no incumbent, no seed). pilot-pin: an
        # incumbent that fails a public case at its pin qualification. pilot-inc: an eligible incumbent and an archived
        # entrant awaiting qualification, its authors recorded.
        self.assertEqual(registry.records(h.base, h.key(NEW)), [])
        pin_sha = h.incumbent(PIN, "pin-b")
        inc_sha = h.incumbent(INC, "inc-a")
        arch_sha = h.archived(INC, "arch-a")
        h.blocked = {"pin-b": {"tiny_instance"}}
        h.values = {"pin-b": 13.0, "inc-a": 10.0, "inc-a-h": 11.0, "arch-a": 10.5}
        for slug in SLUGS:  # the fresh line of the opus-author track wins each comparison
            h.values |= {f"{slug}-opus-author-m1-h": 12.0, f"{slug}-gpt-author-m1-h": 11.5}
        h.partial = INC
        h.releases[INC] = reply(answered=SOL)  # the winner's approval: Astra requested, Sol answered
        before = h.tmp / "packages" / "before"  # a package staged from the registry as it was
        submission.build(h.base, [PIN, INC], before, data_dir=h.data, log=lambda m: None)
        self.assertEqual(submission.verify(h.base, before), {"ok": True, "problems": []})

        # --- the launch: pilot-new and pilot-pin run through; Ctrl+C during pilot-inc's opus-author A3 search
        h.kill = (INC, "opus-author")
        with self.assertRaises(runner.Interrupted):
            h.launch(SLUGS)
        closed = self.interrupted(h)
        budget_path = h.folder(INC) / paired.BUDGET
        declared = budget_path.read_bytes()
        runner.reset_interrupt()  # the user starts fora.run --paired --run-id P1 again, 40 minutes later
        h.clock.advance(PAUSE_S)
        summary = h.launch([INC], run_id="P1")
        self.assertEqual(budget_path.read_bytes(), declared)  # never declared again: the clock never restarts
        self.deadline_across_the_resume(h, json.loads(declared))
        self.closed_track_kept(h, closed, summary)

        records = {s: json.loads((h.folder(s) / paired.FINAL / paired.RECORD).read_text()) for s in SLUGS}
        for slug in SLUGS:
            with self.subTest(slug=slug):
                self.tracks_closed_before_validation(h, slug, records[slug])
                self.identities(h, slug, records[slug])
        self.no_parent(h, records[NEW])
        self.failed_pin(h, records[PIN], pin_sha)
        self.archived_entrant(h, records[INC], arch_sha)
        self.partial_checker_results(h, records[INC], inc_sha)
        self.silent_fallback_held_everywhere(h, records[INC], summary, inc_sha)
        self.stale_then_fresh_package(h, before, records, inc_sha, pin_sha)

    # ------------------------------------------------------------------------------------------- the interrupt
    def interrupted(self, h: Pilot) -> dict:
        """Both finished problems were finalized. In pilot-inc the gpt-author track had closed (its shortlist final)
        and the opus-author track was killed during its improve phase; nothing of the common comparison ran. Returns
        the closed track's state."""
        self.assertEqual([s for s, _ in h.finalized], [NEW, PIN])
        self.assertFalse((h.folder(INC) / paired.FINAL / paired.RECORD).exists())
        killed, closed = (coordinator.load_state(h.folder(INC) / n) for n in NAMES)
        self.assertEqual(killed["status"], runner.INTERRUPTED)
        self.assertEqual([i["started"] for i in killed["interruptions"]], [True])  # stopped during its improve phase
        self.assertFalse((killed.get("paired") or {}).get("closed"))
        self.assertEqual(killed["clock"]["phase_started"], None)  # fora.run closed the killed phase's clock
        self.assertEqual(closed["status"], "closed")
        self.assertTrue(closed["paired"]["closed"] and closed["paired"]["nominees"])
        self.assertNotIn("interruptions", closed)
        return closed

    def closed_track_kept(self, h: Pilot, before: dict, summary: dict) -> None:
        """Found by this pilot: the resume relaunched both phases of the track that had closed before the interrupt,
        so its A6 probes, A3 searches and C3 reviews ran again and its final shortlist was replaced. A resume now
        launches nothing for a closed track (fora.paired.run_all, "closed"): its record stands as it was closed."""
        after = coordinator.load_state(h.folder(INC) / NAMES[1])
        for field in ("closed", "nominees", "calls_used"):
            self.assertEqual(after["paired"][field], before["paired"][field], field)
        self.assertEqual(after["history"], before["history"])
        row = next(p for p in summary["problems"] if p["slug"] == INC)
        self.assertEqual({k: v for k, v in row["exit"].items() if k.startswith(NAMES[1])},
                         {f"{NAMES[1]}:baseline": "closed", f"{NAMES[1]}:improve": "closed"})

    def deadline_across_the_resume(self, h: Pilot, budget: dict) -> None:
        """Task 1: the declared deadline is every process's limit, at launch and on resume: 40 minutes of pause are
        spent, [budget] compute_minutes (100) never clips the grant, and nothing restarts the window."""
        mine = [x for x in h.launches if x["slug"] == INC]
        first = min(x["now"] for x in mine)
        self.assertAlmostEqual(budget["tracks_deadline"] - first, budget["tracks_window_s"], delta=60.0)
        for x in mine:
            self.assertEqual(x["deadline_at"], budget["tracks_deadline"])
            self.assertEqual(x["deadline"], budget["tracks_deadline"])
            self.assertEqual((x["clock"]["mode"], x["clock"]["deadline_at"]), ("paired", budget["tracks_deadline"]))
        resumed = [x for x in mine if x["now"] - first >= PAUSE_S]
        self.assertEqual([(x["track"], x["phase"], x["status_before"]) for x in resumed],
                         [(NAMES[0], "baseline", runner.INTERRUPTED), (NAMES[0], "improve", "verified")])
        for x in resumed:
            self.assertLessEqual(x["remaining_s"], budget["tracks_window_s"] - PAUSE_S)
            self.assertGreater(x["remaining_s"], budget["tracks_window_s"] - PAUSE_S - 300.0)
            self.assertGreater(x["remaining_s"], 100 * 60.0)  # more than [budget] compute_minutes: the grant stands

    # ------------------------------------------------------------------------------------------- every problem
    def tracks_closed_before_validation(self, h: Pilot, slug: str, record: dict) -> None:
        """Both workers closed (finished, nominating at most one reviewed candidate per starting point) before the
        common comparison opened the validation suites, which no track ever ran and which retired with it."""
        states = {n: coordinator.load_state(h.folder(slug) / n) for n in NAMES}
        closed = []
        for name, state in states.items():
            self.assertEqual(state["status"], "closed", name)
            self.assertEqual(record["tracks"][name]["status"], "closed")
            closed.append(state["paired"]["closed"])
            self.assertLessEqual(len(state["paired"]["nominees"]), 2)
            reports = [json.loads(p.read_text()) for p in (h.folder(slug) / name / "solutions").rglob("*.json")
                       if p.name != "candidate.json"]
            self.assertFalse([r for rep in reports for r in rep.get("results") or []
                              if r.get("kind") in (VALIDATION, ADV_VALIDATION)])
        started = next(t for s, t in h.finalized if s == slug)
        self.assertGreater(started, max(closed))
        final = coordinator.load_state(h.folder(slug) / paired.FINAL)
        decision = next(d for d in final["decisions"] if d["kind"] == "paired")
        self.assertGreater(decision["time"], max(closed))
        self.assertEqual(len(decision["suite_ids"]), 4)  # ordinary and adversarial of each track, opened here
        store = suites.Store.of(h.base, slug, h.problems[slug])
        self.assertTrue(all(store.suite(s)["status"] == "retired" for s in decision["suite_ids"]))

    def identities(self, h: Pilot, slug: str, record: dict) -> None:
        """Task 8: every answered call names the model that answered; in each track the authors are one family and
        A5 the other, as pinned; every nominee's review binding is independent."""
        for name in NAMES:
            authors, reviewer = (OPUS, ASTRA) if name == "opus-author" else (ASTRA, OPUS)
            rows = [r for r in calls(h.folder(slug) / name) if "error" not in r]
            self.assertTrue(rows)
            self.assertTrue(all(r.get("answered") == r["model"] for r in rows), name)  # no fallback inside a track
            self.assertEqual({r["model"] for r in rows if r["role"].startswith("a5")}, {reviewer})
            self.assertEqual({r["model"] for r in rows if r["role"].split(":")[0] in ("a1", "a2", "a3", "a6")},
                             {authors})
            answered = record["tracks"][name]["answered"]  # requested model -> {the model that answered: calls}
            self.assertEqual({k: set(v) for k, v in answered.items()}, {authors: {authors}, reviewer: {reviewer}})
            for nominee in coordinator.load_state(h.folder(slug) / name)["paired"]["nominees"]:
                path = h.folder(slug) / name / nominee["review_record"]
                bound = json.loads(path.with_name(path.stem + ".binding.json").read_text())
                self.assertEqual((bound["reviewer_models_used"], bound["independent"]), ([reviewer], True))
                self.assertIn(authors, bound["author_models_used"])

    # ------------------------------------------------------------------------------------------- per scenario
    def no_parent(self, h: Pilot, record: dict) -> None:
        """No incumbent and nothing to seed from: fresh solvers only, a first release without a claimed gain,
        approved by the model opposite its authors."""
        self.assertIsNone(record["pin"]["sha256"])
        self.assertIn("first run", record["pin"]["why"])
        for name in NAMES:
            lines = coordinator.load_state(h.folder(NEW) / name)["paired"]["lines"]
            self.assertIsNone(lines["incumbent"].get("parent"))
            self.assertIn("no eligible incumbent", lines["incumbent"]["why"])
        self.assertEqual({o[2] for o in h.order if o[0] == "evolve" and o[2].startswith(NEW)},
                         {f"{NEW}-{n}-m1" for n in NAMES})
        self.assertIsNone(record["control"])
        self.assertEqual((record["outcome"]["outcome"], record["decision"]["released"]), ("first", "O/fresh"))
        approved = binding(h.folder(NEW) / paired.FINAL, a5.APPROVAL)
        self.assertEqual((approved["decision"], approved["review_status"], approved["reviewer_models_used"],
                          approved["author_models_used"]), (PASS, "independent", [ASTRA], [OPUS]))
        self.assertEqual(registry.view(h.base, h.key(NEW))["incumbent"], record["decision"]["sha256"])

    def failed_pin(self, h: Pilot, record: dict, pin_sha: str) -> None:
        """The incumbent failed a public case at its pin qualification: suspended with its failed case, never a
        control or a starting point; the winner is adopted without a claimed gain and the suspended bytes, measured as
        the non-competing reference, flag it as a quality regression (never a block)."""
        self.assertEqual((record["pin"]["sha256"], record["pin"]["suspended"], record["pin"]["qualified"]),
                         (pin_sha, True, False))
        view = registry.view(h.base, h.key(PIN))
        self.assertIn(pin_sha, view["suspended"])
        pin = json.loads((h.folder(PIN) / paired.PIN).read_text())
        self.assertEqual(pin["qualification"]["failed"], ["tiny_instance"])
        self.assertEqual(len(registry.failures(h.base, h.key(PIN), pin_sha)), 1)  # its failed case, as a regression row
        self.assertFalse([o for o in h.order if o[0] == "evolve" and o[2].startswith("pin-b")])  # never developed
        self.assertIsNone(record["control"])
        self.assertEqual((record["outcome"]["outcome"], record["decision"]["released"]), ("first", "O/fresh"))
        self.assertEqual(view["incumbent"], record["decision"]["sha256"])
        self.assertEqual((record["reference"]["comparison"], record["reference"]["evidence"]), ("measured", "complete"))
        self.assertTrue(record["time_check"]["reference"]["counted"])
        note = record["decision"]["quality_regression"]
        self.assertEqual((note["against"], note["reference_V"], note["V"]), (pin_sha, 1.3, 1.2))

    def archived_entrant(self, h: Pilot, record: dict, arch_sha: str) -> None:
        """Task 9: the archived candidate is routed "awaiting" and the rotation reserves it before dispatch; the
        common comparison measures it once and qualifies it (it loses); it is stamped compared for the rotation."""
        budget = json.loads((h.folder(INC) / paired.BUDGET).read_text())
        self.assertEqual(budget["plan"]["routes"], {arch_sha: "awaiting"})
        self.assertEqual(budget["contenders"]["historical_hashes"], [arch_sha])
        name = f"arch/{arch_sha[:12]}"
        self.assertEqual(record["contenders"].count(name), 1)
        self.assertEqual([(r["sha256"], r["outcome"]) for r in record["archived"]], [(arch_sha, "qualified")])
        self.assertIn(arch_sha, registry.view(h.base, h.key(INC))["qualified"])
        self.assertIn(arch_sha, record["rotation"]["compared"])
        self.assertIn(arch_sha, paired.deferred_record(h.base, h.key(INC))["compared"])

    def partial_checker_results(self, h: Pilot, record: dict, inc_sha: str) -> None:
        """Task 4: on the comparison's first attempt the checker crashed on one answer and another row never came
        back: both unknown, rerun for every contender under the same limits, never a failure of the solver."""
        self.assertEqual(len(h.partial_hits), 1, h.partial_hits)
        hit = h.partial_hits[0]
        retried = {e["tag"] for e in h.final_evals if e["slug"] == INC and "retry" in e["where"]}
        measured = {e["tag"] for e in h.final_evals if e["slug"] == INC and "retry" not in e["where"]
                    and "/final/runs/" in e["where"] and "/paired" in e["where"]}
        self.assertEqual(retried, measured)  # every contender, not only the one whose rows were missing
        self.assertIn(hit["tag"], retried)
        rows = {r["name"]: r for r in record["head_to_head"]}
        self.assertTrue(all(r["unmeasured"] == 0 and not r["blockers"] for r in rows.values()), rows)
        trail = record["measurement"]  # the saved evidence of the unknowns and the retry (see RetryTrail)
        self.assertEqual(trail["infrastructure"], {"checker error (defective test)": 1, "missing measurement": 1})
        self.assertEqual((trail["incomplete"], trail["superseded"]), (0, []))
        self.assertTrue(trail["retried"] and all(r["cases"] == ["2 sealed case(s)"] for r in trail["retried"]))
        self.assertFalse({hit["checker_error"], hit["missing"]} & {a["case"] for a in trail["attempts"]})
        self.assertEqual(record["report"]["decision"]["evidence"], "complete")
        self.assertEqual(registry.failures(h.base, h.key(INC), inc_sha), [])  # nothing recorded against the control
        self.assertNotIn(inc_sha, registry.view(h.base, h.key(INC))["suspended"])

    def silent_fallback_held_everywhere(self, h: Pilot, record: dict, summary: dict, inc_sha: str) -> None:
        """Task 8: Sol answered the approval Astra was asked for. The comparison promoted O/fresh; C5's approval is not
        independent, the release holds, the eligible incumbent stays, and every report says so."""
        final = h.folder(INC) / paired.FINAL
        self.assertEqual((record["outcome"]["outcome"], record["outcome"]["winner"]), ("promote", "O/fresh"))
        approved = binding(final, a5.APPROVAL)
        self.assertEqual((approved["decision"], approved["review_status"], approved["independent"]),
                         (HOLD, "unverified", False))
        self.assertEqual(approved["reviewer_models_used"], [SOL])
        self.assertEqual(approved["reviewer_fallback"], [{"requested": ASTRA, "answered": SOL}])
        self.assertIn("silent provider fallback", approved["not_independent"])
        self.assertEqual(record["answered_final"], {ASTRA: {SOL: 1}})
        winner = record["release"]["sha256"]
        # held in every report: paired.json, the final step's state, the launch summary and its table, the registry
        self.assertEqual((record["decision"]["released"], record["decision"]["outcome"]), (None, "hold"))
        self.assertIn("silent provider fallback", record["decision"]["why"])
        winner_report = record["report"]["challengers"]["O/fresh"]
        self.assertTrue(winner_report["comparison"]["accepted"])
        self.assertFalse(winner_report["accepted"])
        self.assertEqual(winner_report["verdict"], "held")
        self.assertIs(record["release"]["passed"], False)
        self.assertEqual(record["release"]["approval"]["decision"], HOLD)
        releases = coordinator.load_state(final)["releases"]
        self.assertEqual([(r["passed"], bool(r["published"]), r["candidate"], r["approval"]["review_status"])
                          for r in releases], [(False, False, record["release"]["candidate"], "unverified")])
        row = next(p for p in summary["problems"] if p["slug"] == INC)
        self.assertEqual((row["decision"]["released"], row["decision"]["outcome"]), (None, "hold"))
        self.assertEqual(summary["released"], 0)
        self.assertIn(f"{INC}: ", paired.table(summary))
        self.assertIn("nothing released", paired.table(summary))
        whole = paired.summarize(h.tmp / "runs", list(SLUGS), {s: "P1" for s in SLUGS})
        self.assertEqual({p["slug"]: p["decision"]["released"] for p in whole["problems"]},
                         {NEW: "O/fresh", PIN: "O/fresh", INC: None})
        view = registry.view(h.base, h.key(INC))
        self.assertEqual(view["incumbent"], inc_sha)
        self.assertIsNone(registry.record(h.base, h.key(INC), winner))  # never recorded, never eligible
        self.assertFalse([e for e in registry.history(h.base, h.key(INC)) if e["action"] == "publish"
                          and e["sha"] != inc_sha])

    def stale_then_fresh_package(self, h: Pilot, before: Path, records: dict, inc_sha: str, pin_sha: str) -> None:
        """Task 6: the package staged before the launch is stale (pilot-pin's incumbent was suspended, pilot-inc's
        registry moved): verify fails and says why. A fresh snapshot carries every decision as made: two first
        releases (one flagged as a quality regression) and pilot-inc's unchanged incumbent, not its held winner."""
        stale = submission.verify(h.base, before)
        self.assertFalse(stale["ok"])
        problems = stale["problems"]
        self.assertTrue(any(p.startswith("invalidated in the registry:") for p in problems), problems)
        self.assertIn(f"{PIN}: {pin_sha[:12]} is suspended: paired-run qualification failed on ['tiny_instance']",
                      problems)
        self.assertTrue(any(p.startswith(f"{INC}: stale: generation") for p in problems), problems)
        fresh = h.tmp / "packages" / "after"
        manifest = submission.build(h.base, list(SLUGS), fresh, data_dir=h.data, log=lambda m: None)
        self.assertEqual(submission.verify(h.base, fresh), {"ok": True, "problems": []})
        rows = {r["problem"]: r for r in manifest["problems"]}
        self.assertEqual({s: (r["status"], r["sha256"]) for s, r in rows.items()},
                         {NEW: ("incumbent", records[NEW]["decision"]["sha256"]),
                          PIN: ("incumbent", records[PIN]["decision"]["sha256"]), INC: ("incumbent", inc_sha)})
        self.assertNotIn(records[INC]["release"]["sha256"], manifest["files"].values())
        self.assertEqual((manifest["counts"]["incumbent"], manifest["fallback_entries"]), (3, []))
        self.assertEqual(manifest["quality_regressions"], [PIN])
        self.assertIn("QUALITY REGRESSION", rows[PIN]["quality_regression"])


class RetryTrail(unittest.TestCase):
    """Found by this pilot: the common comparison retried a checker error and a missing row for every contender, but
    paired.json and the final step's state kept no trace of it (a single track's comparison.json keeps its
    "measurement"). paired.json "measurement" now keeps the retries, the infrastructure failures by cause and every
    attempt, the scored (sealed) case names as counts."""

    def test_paired_json_keeps_the_retries_and_the_infrastructure_failures_of_the_comparison(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        first = []

        def rewrite(where, row):  # the control's first attempt: one checker crash on an ordinary validation case
            if "/final/runs/control/paired" in where and "retry" not in where and row.kind == VALIDATION \
                    and not first:
                first.append(row.case)
                return replace(row, status=CHECKER_ERROR, message="checker crashed", objective=None, checked=False)
            return row

        with during_finalize(h, rewrite):
            record = h.run()
        self.assertEqual(len(first), 1)
        self.assertEqual(record["report"]["decision"]["evidence"], "complete")  # measured by the retry
        trail = record["measurement"]
        self.assertEqual(trail["infrastructure"], {"checker error (defective test)": 1})
        self.assertEqual([r["cases"] for r in trail["retried"]], [["1 sealed case(s)"]])
        self.assertEqual(trail["incomplete"], 0)
        causes = {(a["contender"], a["attempt"], a["cause"]) for a in trail["attempts"] if a["case"] == "a sealed case"
                  and a["cause"] != "ok"}
        self.assertEqual(causes, {("control", 0, "infrastructure")})
        self.assertNotIn(first[0], json.dumps(trail))  # a scored case is named only after its decision discloses it


class ResumeKeepsClosedTracks(unittest.TestCase):
    """Found by this pilot: `fora.run --paired --run-id` relaunched both phases of a track that had closed before the
    interrupt (its shortlist final), with fake coordinators: only the interrupted track runs again."""

    def test_a_resume_launches_nothing_for_a_track_that_closed(self):
        tmp = temp_root(self, "fora-resume-")
        data = data_with(tmp, ["p1"])
        settings = paired_settings(tmp, "paired.compute_minutes=200", "paired.final_minutes=5")
        launched, closed = [], threading.Event()

        def coordinator_run(slug, phase, *, root, run_id, python, data, sets, out, timeout=None):
            track = run_id.split("/")[1]
            launched.append((len(runs), track, phase))
            if (len(runs), track, phase) == (1, NAMES[1], "improve"):  # gpt-author closes its track
                state = coordinator.new_state(slug, run_id)
                state.update(status="closed", phase="improve", paired={"closed": time.time(), "nominees": []})
                coordinator.save_state(Path(out).parent, state)
                closed.set()
            elif (len(runs), track, phase) == (1, NAMES[0], "improve"):  # Ctrl+C while opus-author improves
                closed.wait(30)
                runner.interrupt()
                return 130
            return 0

        runs: list[str] = []

        def run_all(**kw):
            runs.append("run")
            return paired.run_all(["p1"], root=tmp, settings=settings, python="py", data=str(data), sets=[],
                                  concurrency=2, stamp="S1", **kw)

        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(runner, "run_coordinator", coordinator_run), \
                mock.patch.object(paired, "_run_finalize_process", lambda slug, *a, **k: 0), \
                mock.patch.object(runner, "_say"):
            with self.assertRaises(runner.Interrupted):
                run_all()
            runner.reset_interrupt()
            summary = run_all(run_id="S1")
        self.assertEqual(sorted(x[1:] for x in launched if x[0] == 2), [(NAMES[0], "baseline"), (NAMES[0], "improve")])
        self.assertEqual({k: v for k, v in summary["problems"][0]["exit"].items() if k.startswith(NAMES[1])},
                         {f"{NAMES[1]}:baseline": "closed", f"{NAMES[1]}:improve": "closed"})
        self.assertEqual(coordinator.load_state(tmp / "runs" / "p1" / "S1" / NAMES[1])["status"], "closed")


if __name__ == "__main__":
    unittest.main()
