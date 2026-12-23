"""Issue 14: a frozen protocol can be lost or changed without a hold (fora/paired.py finalize, load_protocol,
apply_protocol, resolved_protocol), offline on the toy fixture with the mocked agents of tests.test_paired.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_frozen.py' -v

finalize reads the launch metadata first; when it records a protocol digest, protocol.json must be readable, of a
known version, and its recomputed digest must match both its own and the launch record. The protocol binds the whole
registry key (specification, checker, environment). A missing or malformed file, a rewritten threshold, a changed or
removed checker and a changed environment hold BEFORE validation opens; an unrelated local settings edit uses the saved
settings and records the difference. Only a run whose launch record names no protocol (prepared before freezing) is
finalized as legacy.
"""

import json
import shutil
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, paired, registry, selection
from tests.support import algo_python
from tests.test_paired import Paired


def finalize_after(h: Paired, change=None, *, problem=None, patches=(), sets=()):
    """Patch paired.finalize: before it runs, `change(run_dir)` edits the run folder (the tracks have closed); finalize
    gets `problem` instead of the launch's and `sets` on top of the launch's, under `patches`. Returns (patch, ran):
    `ran` collects the contenders that ran a case of the common comparison."""
    original = paired.finalize
    ran: set = set()

    def wrapped(launch_problem, run_dir, **kw):
        if change is not None:
            change(Path(run_dir))
        kw["sets"] = list(kw.get("sets") or []) + list(sets)

        def evaluate(source, cases, *, slug, python, checker, workers=2, keep=None):
            where = Path(str(keep or ""))
            if where.parent.parent.name == "runs" and where.parent.parent.parent.name == "final":
                ran.add(where.parent.name)
            return h.evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)

        active = [mock.patch.object(engine, "evaluate", side_effect=evaluate), *patches]
        for patch in active:
            patch.start()
        try:
            return original(problem or launch_problem, run_dir, **kw)
        finally:
            for patch in reversed(active):
                patch.stop()

    return mock.patch.object(paired, "finalize", side_effect=wrapped), ran


def rewrite(path: Path, edit) -> None:
    path.chmod(0o644)
    path.write_text(edit(path.read_text()))


def rewrite_json(path: Path, edit) -> None:
    rewrite(path, lambda text: json.dumps(edit(json.loads(text)), indent=2))


class FrozenProtocolIntegrity(unittest.TestCase):
    def run_with(self, change=None, **kw) -> tuple[Paired, dict, set]:
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}  # a gain: without the hold the comparison would promote
        patch, ran = finalize_after(h, change, **kw)
        with patch:
            record = h.run()
        return h, record, ran

    def assert_held_unopened(self, h: Paired, record: dict, ran: set, *words: str) -> None:
        protocol = record["protocol"]
        self.assertTrue(protocol["held"], protocol)
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(ran, set())  # nothing ran: validation never opened
        self.assertFalse(coordinator.load_state(h.run_dir / "final").get("decisions"))
        self.assertNotIn("contenders", record)
        text = json.dumps(protocol) + record["decision"]["why"]
        for word in words:
            self.assertIn(word, text)
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], record["pin"]["sha256"])  # nothing published

    def test_the_protocol_binds_the_whole_registry_key(self):
        h = Paired(self)
        paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        protocol = json.loads((h.run_dir / "protocol.json").read_text())
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(protocol["version"], paired.PROTOCOL_VERSION)
        self.assertEqual(protocol["problem"], {"slug": h.problem.slug, "specification": key["spec"],
                                               "checker": key["checker"], "environment": key["env"],
                                               "key_id": registry.key_id(key), "direction": h.problem.direction})

    def test_a_missing_protocol_file_holds(self):
        h, record, ran = self.run_with(lambda run_dir: (run_dir / "protocol.json").unlink())
        self.assert_held_unopened(h, record, ran, "missing")

    def test_a_malformed_protocol_file_holds(self):
        for broken in ("{not json", "[1, 2]", json.dumps({"selection": {}})):
            with self.subTest(broken=broken[:12]):
                h, record, ran = self.run_with(lambda run_dir, b=broken: rewrite(run_dir / "protocol.json", lambda t: b))
                self.assert_held_unopened(h, record, ran, "protocol.json")

    def test_a_rewritten_threshold_with_a_stale_digest_holds(self):
        def zero(data):
            data["selection"]["min_ordinary"] = 0  # the digest field is left as frozen
            return data

        h, record, ran = self.run_with(lambda run_dir: rewrite_json(run_dir / "protocol.json", zero))
        self.assert_held_unopened(h, record, ran, "digest")

    def test_a_rewritten_threshold_with_a_recomputed_digest_still_differs_from_the_launch_record(self):
        def zero(data):
            data["selection"]["min_ordinary"] = 0
            data["digest"] = config.protocol_digest(data)  # self-consistent, but not what the launch recorded
            return data

        h, record, ran = self.run_with(lambda run_dir: rewrite_json(run_dir / "protocol.json", zero))
        self.assert_held_unopened(h, record, ran, "launch")

    def test_an_unknown_protocol_version_holds(self):
        def old(data):
            data["version"] = 1
            data["digest"] = config.protocol_digest(data)
            return data

        def both(run_dir):
            rewrite_json(run_dir / "protocol.json", old)
            digest = json.loads((run_dir / "protocol.json").read_text())["digest"]
            rewrite_json(run_dir / "budget.json", lambda b: b | {"protocol_digest": digest})

        h, record, ran = self.run_with(both)
        self.assert_held_unopened(h, record, ran, "version")

    def test_a_changed_or_removed_checker_holds(self):
        h0 = Paired(self)
        copy = h0.tmp / "checker" / Path(h0.problem.checker).name
        copy.parent.mkdir(parents=True)
        shutil.copy(h0.problem.checker, copy)
        copy.write_text(copy.read_text() + "\n# a changed checker\n")
        for label, checker in (("changed", str(copy)), ("removed", None)):
            with self.subTest(checker=label):
                h, record, ran = self.run_with(problem=replace(h0.problem, checker=checker))
                self.assert_held_unopened(h, record, ran, "problem.checker")

    def test_a_changed_environment_holds(self):
        h, record, ran = self.run_with(patches=[mock.patch.object(registry, "env_digest", return_value="e" * 64)])
        self.assert_held_unopened(h, record, ran, "problem.environment")

    def test_an_unrelated_local_settings_edit_uses_the_saved_settings_and_records_the_difference(self):
        h, record, ran = self.run_with(sets=["run.workers=1", "selection.min_gain=0.3"])
        protocol = record["protocol"]
        self.assertFalse(protocol["held"], protocol)
        self.assertEqual(protocol["applied"], "saved protocol")
        self.assertEqual(protocol["integrity"], [])
        paths = {d["path"] for d in protocol["differences"]}
        self.assertTrue({"limits.workers", "selection.min_gain"} <= paths, paths)
        self.assertEqual(protocol["digest_used"], protocol["digest"])
        self.assertEqual(record["policy"]["min_gain"], 2e-4)  # the saved setting
        self.assertEqual(record["outcome"]["outcome"], "promote", record["outcome"]["why"])
        self.assertTrue(ran)
        for name in ("opus-author", "gpt-author"):  # plan task 8: each worker phase ran under the frozen protocol
            gates = record["tracks"][name]["protocol"]
            self.assertEqual({p: (g["digest"], g["held"]) for p, g in gates.items()},
                             {p: (protocol["digest"], False) for p in ("baseline", "improve")})

    def test_a_modern_run_whose_launch_references_are_deleted_holds(self):
        """Plan task 8: deleting launch.json and stripping the digest from pin.json and budget.json never turns a run
        prepared after protocol freezing into a legacy run, whether protocol.json stays or goes too."""
        def strip(run_dir: Path, *, protocol_too: bool) -> None:
            (run_dir / "launch.json").unlink()
            for name in ("pin.json", "budget.json"):
                rewrite_json(run_dir / name, lambda d: {k: v for k, v in d.items() if k != "protocol_digest"})
            if protocol_too:
                (run_dir / "protocol.json").unlink()

        h, record, ran = self.run_with(lambda run_dir: strip(run_dir, protocol_too=False))
        self.assert_held_unopened(h, record, ran, "no launch record")
        h, record, ran = self.run_with(lambda run_dir: strip(run_dir, protocol_too=True))
        self.assert_held_unopened(h, record, ran, "missing", "stripped")

    def test_one_stripped_digest_holds_although_the_others_remain(self):
        for name in ("pin.json", "budget.json"):
            with self.subTest(name=name):
                h, record, ran = self.run_with(lambda run_dir, n=name: rewrite_json(
                    run_dir / n, lambda d: d | {"protocol_digest": None}))
                self.assert_held_unopened(h, record, ran, "stripped", name)

    def test_a_deleted_launch_record_alone_is_covered_by_the_pin_and_the_budget(self):
        h, record, ran = self.run_with(lambda run_dir: (run_dir / "launch.json").unlink())
        self.assertFalse(record["protocol"]["held"], record["protocol"])
        self.assertTrue(ran)

    def test_changed_budget_with_original_protocol_digest_cannot_reach_validation(self):
        h, record, ran = self.run_with(lambda folder: rewrite_json(
            folder / paired.BUDGET, lambda b: b | {"deadline": b["deadline"] + 3600}))
        self.assert_held_unopened(h, record, ran, "budget.json changed after dispatch")

    def test_each_track_must_close_and_authenticate_both_phases_before_common_validation(self):
        for change in ("not closed", "missing digest", "missing phase"):
            with self.subTest(change=change):
                def break_track(folder):
                    path = folder / "gpt-author" / coordinator.STATE
                    state = json.loads(path.read_text())
                    if change == "not closed":
                        state["paired"].pop("closed")
                    elif change == "missing digest":
                        state["protocol"]["baseline"].pop("digest")
                    else:
                        state["protocol"].pop("improve")
                    state["paired"]["nominees"] = []  # a direction without a nominee must still close
                    path.write_text(json.dumps(state))

                _, record, ran = self.run_with(break_track)
                self.assertEqual(record["outcome"]["outcome"], "hold")
                self.assertIn("gpt-author", record["decision"]["why"])
                self.assertNotIn("suites", record["evidence"])
                self.assertFalse(ran)

    def test_a_rewritten_launch_record_holds(self):
        h, record, ran = self.run_with(lambda run_dir: rewrite_json(
            run_dir / "launch.json", lambda d: d | {"protocol_digest": "f" * 64}))
        self.assert_held_unopened(h, record, ran, "disagree")

    def test_only_a_demonstrably_older_run_is_legacy(self):
        """The shape of a 20 December 2026 launch record (budget.json with its 14 fields, pin and budget made before
        protocol freezing existed, no protocol.json, no launch.json) is finalized as legacy, under the current
        settings, said so. Remove any one of those conditions and the run holds."""
        legacy_keys = ("calls_total", "compute_minutes", "deadline", "declared", "estimate", "experiment",
                       "incumbent_public_seconds", "per_line", "problem", "reserve_rule", "reserve_s", "short", "tracks",
                       "tracks_deadline")
        old = paired.FREEZING_SINCE - 3600.0

        def twentieth(run_dir: Path, *, declared: float = old, extra: dict | None = None) -> None:
            (run_dir / paired.DISPATCH).unlink()
            (run_dir / "protocol.json").unlink()
            (run_dir / "launch.json").unlink()
            rewrite_json(run_dir / "budget.json", lambda b: {k: v for k, v in b.items() if k in legacy_keys}
                         | {"declared": declared} | (extra or {}))
            rewrite_json(run_dir / "pin.json", lambda p: {k: v for k, v in p.items()
                                                          if k not in ("protocol_digest", "launch_version")}
                         | {"time": old})

        h, record, ran = self.run_with(twentieth)
        protocol = record["protocol"]
        self.assertEqual((protocol["frozen"], protocol["held"], protocol.get("legacy")), (False, False, True), protocol)
        self.assertIn("demonstrably older", protocol["why"])
        self.assertTrue(ran)
        for label, change in (("declared after freezing", lambda d: twentieth(d, declared=paired.FREEZING_SINCE + 1)),
                              ("a modern field", lambda d: twentieth(d, extra={"plan": {}})),
                              ("a protocol file", lambda d: (twentieth(d), (d / "protocol.json").write_text("{}")))):
            with self.subTest(label):
                h, record, ran = self.run_with(change)
                self.assert_held_unopened(h, record, ran, "protocol.json")


class FrozenContentTests(unittest.TestCase):
    """Plan task 8: the protocol binds the full problem key, checker, environment, model pair, code, the whole
    effective configuration (budgets and any opt-in strategy section included, without naming them), the seeds,
    references and selection rules, under one canonical digest over its whole content."""

    def frozen(self, *sets: str) -> tuple[Paired, dict, dict]:
        h = Paired(self, sets=list(sets))
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        return h, json.loads((h.run_dir / "protocol.json").read_text()), budget

    def test_the_protocol_binds_the_whole_experiment(self):
        h, protocol, budget = self.frozen("paired.compute_minutes=180", "selection.repeats=2")
        self.assertEqual(protocol["review"]["pair"], {"opus": "claude-opus-5-5", "gpt": "gpt-6.3-astra"})
        self.assertEqual(protocol["code"]["digest"], config.code_revision()["digest"])
        self.assertEqual(protocol["selection"]["weights"], {"ordinary": 0.7, "adversarial": 0.3})
        configuration = protocol["configuration"]
        self.assertEqual(configuration["paired"]["compute_minutes"], 180)  # the budgets
        self.assertEqual(configuration["selection"]["repeats"], 2)
        self.assertEqual(configuration["budget"]["calls"]["a3"], h.base.budget["calls"]["a3"])
        self.assertEqual(configuration["run"]["docker"], False)  # the launch's --set items
        for process_key in ("track", "paired", "deadline_at", "protocol_digest"):
            self.assertNotIn(process_key, configuration["run"])
        self.assertEqual(protocol["seeds"]["repeats"], 2)
        self.assertIn("validation", protocol["seeds"]["a5_blocks"])
        self.assertEqual(protocol["references"]["direction"], h.problem.direction)
        launch = json.loads((h.run_dir / "launch.json").read_text())
        pin = json.loads((h.run_dir / "pin.json").read_text())
        self.assertEqual({launch["protocol_digest"], pin["protocol_digest"], budget["protocol_digest"]},
                         {protocol["digest"]})
        self.assertTrue(budget["protocol"]["authenticated"])

    def test_a_new_section_or_key_is_bound_without_being_named(self):
        """A section this code never names (an opt-in [strategy] section of a later change) is part of the frozen
        configuration: its value changes the digest, and a protocol carrying it authenticates (an unknown key the
        digest covers is never rejected)."""
        h1, with_off, _ = self.frozen("future_section.switch=false")
        h2, with_on, _ = self.frozen("future_section.switch=true")
        self.assertEqual(with_off["configuration"]["future_section"], {"switch": False})
        self.assertNotEqual(with_off["digest"], with_on["digest"])
        self.assertEqual([d["path"] for d in config.protocol_differences(with_off, with_on)],
                         ["configuration.future_section.switch"])
        unknown = dict(with_off, strategy={"alns": False, "hybrid": {"enabled": False}})  # a top-level entry of its own
        unknown["digest"] = config.protocol_digest(unknown)
        self.assertNotEqual(unknown["digest"], with_off["digest"])
        folder = h1.tmp / "unknown"
        folder.mkdir()
        (folder / "protocol.json").write_text(json.dumps(unknown))
        (folder / "launch.json").write_text(json.dumps({"version": 1, "protocol_digest": unknown["digest"]}))
        saved, problems = paired.authenticate(folder)
        self.assertEqual(problems, [])
        self.assertEqual(saved["strategy"]["hybrid"], {"enabled": False})

    def test_the_digest_covers_every_field_but_the_volatile_ones(self):
        h, protocol, _ = self.frozen()
        for path in ("configuration.paired.dev_min_minutes", "configuration.data.validation", "seeds.repeats",
                     "references.direction", "review.pair.gpt", "problem.checker", "problem.environment"):
            changed = json.loads(json.dumps(protocol))
            *parents, last = path.split(".")
            table = changed
            for part in parents:
                table = table[part]
            table[last] = "changed"
            self.assertNotEqual(config.protocol_digest(changed), protocol["digest"], path)
        for path in ("time", "sets", "code.commit", "code.dirty"):
            changed = json.loads(json.dumps(protocol))
            *parents, last = path.split(".")
            table = changed
            for part in parents:
                table = table[part]
            table[last] = "changed"
            self.assertEqual(config.protocol_digest(changed), protocol["digest"], path)

    def test_a_resume_never_freezes_again(self):
        h, protocol, _ = self.frozen()
        again = paired.freeze_protocol(h.settings(None), h.problem, h.run_dir)
        self.assertEqual((again["digest"], again["integrity"]), (protocol["digest"], []))
        (h.run_dir / "protocol.json").chmod(0o644)
        (h.run_dir / "protocol.json").unlink()
        lost = paired.freeze_protocol(h.settings(None), h.problem, h.run_dir, log=lambda m: None)
        self.assertFalse((h.run_dir / "protocol.json").exists())  # never re-frozen under the current settings
        self.assertIn("missing", " ".join(lost["integrity"]))


class WorkerProtocolTests(unittest.TestCase):
    """Plan task 8: the digest travels to the workers (track_sets run.protocol_digest); each phase authenticates the
    protocol before any work and runs under the configuration frozen at launch."""

    def test_a_worker_gets_the_frozen_configuration_and_its_own_keys_only(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        sets = [*h.sets, "selection.min_gain=0.3", "budget.repairs=9", *paired.track_sets("opus-author", h.run_dir,
                                                                                          budget)]
        self.assertIn(f"run.protocol_digest={json.dumps(budget['protocol_digest'])}", sets)
        edited = config.load(overrides=coordinator.parse_sets(sets))  # fora.toml as edited during the run
        edited.root = h.tmp
        worker = paired.worker_settings(edited, sets)
        self.assertEqual(worker.extra.get("protocol_applied"), budget["protocol_digest"])
        self.assertEqual(selection.Policy.from_settings(worker).min_gain, 2e-4)  # the frozen value, not 0.3
        self.assertEqual(worker.budget.get("repairs"), h.base.budget.get("repairs"))
        self.assertEqual((worker.run["track"], float(worker.run["deadline_at"]), worker.run["protocol_digest"]),
                         ("opus-author", budget["tracks_deadline"], budget["protocol_digest"]))
        self.assertEqual(worker.models("a1"), ["claude-opus-5-5"])  # the paired models of its track
        self.assertEqual(worker.root, h.tmp)
        check = paired.worker_check(h.run_dir, worker, h.problem)
        self.assertFalse(check["held"], check)
        held = paired.worker_check(h.run_dir, edited, h.problem)  # a worker that bypassed the frozen configuration
        self.assertTrue(held["held"])
        self.assertIn("configuration.selection.min_gain", {d["path"] for d in held["differences"]})

    def test_a_changed_checker_or_environment_holds_a_worker(self):
        h = Paired(self)
        h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        ctx = h.ctx("opus-author")
        copy = h.tmp / "checker" / Path(h.problem.checker).name
        copy.parent.mkdir(parents=True)
        shutil.copy(h.problem.checker, copy)
        copy.write_text(copy.read_text() + "\n# a changed checker\n")
        check = paired.worker_check(h.run_dir, ctx.settings, replace(h.problem, checker=str(copy)))
        self.assertTrue(check["held"])
        self.assertIn("problem.checker", {d["path"] for d in check["differences"]})
        with mock.patch.object(registry, "env_digest", return_value="e" * 64):
            check = paired.worker_check(h.run_dir, ctx.settings, h.problem)
        self.assertIn("problem.environment", {d["path"] for d in check["differences"]})

    def test_a_protocol_changed_after_launch_holds_every_phase_before_any_work(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}

        def tamper():
            rewrite_json(h.run_dir / "protocol.json", lambda d: (d["selection"].update(min_ordinary=0), d)[1]
                         | {"digest": config.protocol_digest(d)})

        with mock.patch.object(coordinator._Run, "_baseline_body") as body, \
                mock.patch.object(coordinator._Run, "_paired_body") as search:
            record = h.run(before_tracks=tamper)
        body.assert_not_called()
        search.assert_not_called()
        for name in ("opus-author", "gpt-author"):
            state = h.state(name)
            self.assertEqual(state["status"], "held")
            self.assertTrue(state["protocol"]["baseline"]["held"])
            self.assertTrue(state["protocol"]["improve"]["held"])
            self.assertEqual(state["paired"]["nominees"], [])
            self.assertIn("not the protocol frozen at launch", state["protocol"]["improve"]["why"])
        self.assertTrue(record["protocol"]["held"])
        self.assertEqual(record["outcome"]["outcome"], "hold")

    def test_a_worker_digest_that_differs_from_the_launch_holds(self):
        h = Paired(self)
        h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        settings = h.ctx("gpt-author").settings
        settings.run["protocol_digest"] = "0" * 64
        check = paired.worker_check(h.run_dir, settings, h.problem)
        self.assertTrue(check["held"])
        self.assertIn("worker (run.protocol_digest)", check["why"])

    def test_worker_limits_must_match_the_dispatched_grant(self):
        h = Paired(self)
        h.pin, h.budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        settings = h.ctx("gpt-author").settings
        settings.run["deadline_at"] += 3600
        self.assertTrue(paired.worker_check(h.run_dir, settings, h.problem)["held"])
        settings.run["deadline_at"] -= 3600
        settings.budget["calls"]["a3"] = 9999
        self.assertTrue(paired.worker_check(h.run_dir, settings, h.problem)["held"])

    def test_a_track_that_ran_under_another_protocol_loses_its_nominees(self):
        state = {"protocol": {"baseline": {"digest": "a" * 64, "held": False}, "improve": {"digest": "b" * 64, "held": False}}}
        self.assertIn("ran under protocol bbbbbbbbbbbb", paired.track_protocol(state, "a" * 64))
        self.assertIsNotNone(paired.track_protocol({"protocol": {"baseline": {"digest": "a" * 64}}}, "a" * 64))
        self.assertIn("held", paired.track_protocol({"protocol": {"improve": {"held": True, "why": "x"}}}, "a" * 64))


class QueueAndResumeTests(unittest.TestCase):
    """Plan task 8 through the scheduler (fora.run --paired): a protocol modified while its problem waits in the queue,
    or before a resume, holds before any phase of that problem starts; the guaranteed chain never runs under it."""

    def setUp(self):
        from fora import run as runner
        from tests.test_run_sched import data_with, paired_settings, temp_root

        self.runner = runner
        self.tmp = temp_root(self, "fora-protocol-queue-")
        self.data = data_with(self.tmp, ["p1", "p2"])
        self.settings = paired_settings(self.tmp, "paired.compute_minutes=300", "paired.final_minutes=1")

    def schedule(self, slugs, *, on_phase=None, run_id=None) -> tuple[dict, list]:
        from tests.test_run_sched import fake_pin

        launched = []

        def coordinator_run(slug, phase, **kw):
            launched.append((slug, phase))
            if on_phase:
                on_phase(slug, phase)
            return 0

        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(self.runner, "run_coordinator", coordinator_run), \
                mock.patch.object(paired, "_run_finalize_process", lambda *a, **k: 0), \
                mock.patch.object(self.runner, "_say"):
            summary = paired.run_all(slugs, root=self.tmp, settings=self.settings, python="py", data=str(self.data),
                                     sets=[], concurrency=2, stamp="S1", run_id=run_id)
        return summary, launched

    def test_a_queued_protocol_modified_while_waiting_holds_its_budget(self):
        folder = self.tmp / "runs" / "p2" / "S1"

        def tamper(slug, phase):
            if slug == "p1" and phase == "baseline" and not (folder / "budget.json").exists():
                rewrite_json(folder / "protocol.json", lambda d: (d["selection"].update(min_gain=0.5), d)[1]
                             | {"digest": config.protocol_digest(d)})

        summary, launched = self.schedule(["p1", "p2"], on_phase=tamper)
        self.assertEqual({s for s, _ in launched}, {"p1"})  # p2 never started a phase
        budget = json.loads((folder / "budget.json").read_text())
        self.assertIn("cannot be authenticated", budget["hold"]["why"])
        self.assertTrue(budget["hold"]["protocol"])
        self.assertFalse(budget["protocol"]["authenticated"])
        launch = json.loads((folder / "launch.json").read_text())
        self.assertEqual(budget["protocol_digest"], launch["protocol_digest"])  # never the rewritten file's digest
        exits = {p["slug"]: p["exit"] for p in summary["problems"]}
        self.assertEqual(exits["p2"]["budget"], "hold")
        p1 = json.loads((self.tmp / "runs" / "p1" / "S1" / "budget.json").read_text())
        self.assertIsNone(p1["hold"])
        self.assertTrue(p1["protocol"]["authenticated"])

    def test_a_resume_with_a_changed_protocol_starts_no_phase(self):
        self.schedule(["p1"])
        folder = self.tmp / "runs" / "p1" / "S1"
        rewrite_json(folder / "protocol.json", lambda d: (d["selection"].update(min_gain=0.5), d)[1]
                     | {"digest": config.protocol_digest(d)})
        summary, launched = self.schedule(["p1"], run_id="S1")
        self.assertEqual(launched, [])
        exit_ = summary["problems"][0]["exit"]
        self.assertEqual(exit_["protocol"], "hold")
        self.assertEqual({k: v for k, v in exit_.items() if ":" in k},
                         {f"{n}:{p}": "held" for n in ("opus-author", "gpt-author") for p in ("baseline", "improve")})
        self.assertEqual(json.loads((folder / "protocol.json").read_text())["selection"]["min_gain"], 0.5)  # kept as
        # found, never re-frozen

    def test_a_dispatched_run_with_missing_or_changed_files_cannot_restart(self):
        self.schedule(["p1"])
        folder = self.tmp / "runs" / "p1" / "S1"
        for name in (paired.BUDGET, paired.PIN, paired.DISPATCH):
            with self.subTest(name=name):
                path = folder / name
                before = path.read_bytes()
                path.unlink()
                _, launched = self.schedule(["p1"], run_id="S1")
                self.assertFalse(launched)
                self.assertFalse(path.exists())
                path.write_bytes(before)
        rewrite_json(folder / paired.BUDGET, lambda b: b | {"tracks_deadline": b["tracks_deadline"] + 48000})
        _, launched = self.schedule(["p1"], run_id="S1")
        self.assertFalse(launched)
        with self.assertRaisesRegex(ValueError, "changed after dispatch"):
            paired.resumed_budget(folder)

    def test_a_queued_resume_keeps_the_original_pin_and_launch_budget(self):
        from fora import problem
        from tests.test_run_sched import fake_pin

        folder = self.tmp / "runs" / "p1" / "S1"
        p = problem.load(self.data / "problems" / "p1")
        paired.freeze_protocol(self.settings, p, folder, log=lambda _: None)
        pin = fake_pin(self.settings, p, folder, python="py")
        self.settings.extra["paired"]["compute_minutes"] = 999
        _, launched = self.schedule(["p1"], run_id="S1")
        self.assertTrue(launched)
        self.assertEqual(json.loads((folder / paired.PIN).read_text()), pin)
        self.assertEqual(paired.resumed_budget(folder)["compute_minutes"], 300)


class BudgetHoldRescueTests(unittest.TestCase):
    def test_the_rescue_never_runs_under_an_unauthenticated_protocol(self):
        h = Paired(self)  # no eligible incumbent: a held budget would run the guaranteed chain
        paired.freeze_protocol(h.base, h.problem, h.run_dir, log=lambda m: None)
        pin = paired.pin_incumbent(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        rewrite_json(h.run_dir / "protocol.json", lambda d: (d["selection"].update(min_ordinary=0), d)[1]
                     | {"digest": config.protocol_digest(d)})
        budget = paired.declare_budget(h.base, h.problem, pin, h.run_dir)
        self.assertIn("protocol", budget["hold"])
        with mock.patch.object(coordinator, "rescue_phase") as rescue:
            record = paired.finalize(h.problem, h.run_dir, python=algo_python(), sets=h.sets, log=lambda m: None,
                                     root=h.tmp)
        rescue.assert_not_called()
        self.assertTrue(record["protocol"]["held"])
        self.assertTrue(record["fallback"]["held"])
        self.assertEqual(record["decision"]["outcome"], "hold")

    def test_an_authenticated_rescue_runs_under_the_frozen_configuration(self):
        h = Paired(self, sets=["paired.dev_min_minutes=100000"])  # the budget holds for time: the chain runs
        paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        seen = {}

        def rescue(problem, ctx):
            seen["min_gain"] = selection.Policy.from_settings(ctx.settings).min_gain
            return {}

        with mock.patch.object(coordinator, "rescue_phase", side_effect=rescue):
            record = paired.finalize(h.problem, h.run_dir, python=algo_python(),
                                     sets=[*h.sets, "selection.min_gain=0.3"], log=lambda m: None, root=h.tmp)
        self.assertFalse(record["protocol"]["held"], record["protocol"])
        self.assertEqual(seen["min_gain"], 2e-4)  # the frozen setting, not the finalize process's edit


if __name__ == "__main__":
    unittest.main()
