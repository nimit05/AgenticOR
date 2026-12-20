"""Paired-run decisions, reserve and protocol (issue register 06, 13 and 14; fora/paired.py, fora/config.py), offline on
the toy fixture with the mocked agents of tests.test_paired.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_paired_protocol.py' -v

06: the same fixture yields a held comparison AND a suspended incumbent (witness kept, stale packages invalidated).
13: the reserve counts every possible contender (historical eligible hashes too), the required regressions, retries
    and Docker; a six-solver comparison is reduced by the declared development rule before validation opens, or held.
14: the evaluation protocol is frozen at launch; finalize uses it, or holds with a difference report when the code or
    the problem changed.
"""

import json
import os
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, paired, registry
from fora.types import HOST_SLEPT, PUBLIC, VALIDATION, Case
from tests.support import algo_python
from tests.test_paired import Paired


def during_finalize(h: Paired, rewrite) -> mock._patch:
    """Patch paired.finalize so that, while it runs, every engine evaluation's rows pass through rewrite(where, row)
    (where: the keep folder of the run, e.g. .../final/runs/control/paired)."""
    original = paired.finalize

    def wrapped(problem, run_dir, **kw):
        def evaluate(source, cases, *, slug, python, checker, workers=2, keep=None):
            report = h.evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)
            report.results = [rewrite(str(keep or ""), r) for r in report.results]
            return report

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            return original(problem, run_dir, **kw)

    return mock.patch.object(paired, "finalize", side_effect=wrapped)


class HeldComparisonSuspends(unittest.TestCase):
    """Issue 06 at the paired level: the control (the pinned incumbent) crashes on a public case of the common comparison
    while a challenger lacks a validation measurement through every retry."""

    def test_the_same_fixture_yields_a_held_comparison_and_a_suspended_incumbent(self):
        h = Paired(self)
        pinned = h.seed_incumbent("inc")
        key = registry.key_of(h.problem, h.base)
        manifest = h.tmp / "packages" / "p1" / "MANIFEST.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}")
        registry.register_package(h.base, manifest, {h.problem.slug: pinned}, "snap-1")
        regression_before = registry.view(h.base, key)["regression"]

        def rewrite(where, row):
            if "/final/runs/control/" in where and row.kind == PUBLIC:
                return replace(row, status="crash", message="Traceback: IndexError", objective=None)
            if "/final/runs/O-fresh/" in where and row.kind == VALIDATION:
                return replace(row, status=HOST_SLEPT, message="The host slept", objective=None)
            return row

        with during_finalize(h, rewrite):
            record = h.run()
        self.assertEqual(record["outcome"]["outcome"], "hold", record["outcome"]["why"])
        self.assertIn("incomplete measurement", record["outcome"]["why"])
        self.assertEqual(record["outcome"]["suspend"], "control")
        view = registry.view(h.base, key)
        self.assertIn(pinned, view["suspended"])  # suspended in the shared registry
        self.assertIsNone(view["incumbent"])
        self.assertGreater(view["regression"], regression_before)  # the witness joined the regression suite
        rows = registry.packages(h.base)
        self.assertFalse(rows[0]["valid"])  # the staged package holding the suspended hash is invalidated
        self.assertEqual(rows[0]["invalidated"]["sha256"], pinned)
        self.assertIsNone(record["decision"].get("kept"))  # a suspended incumbent is never reported as kept
        actions = [e["action"] for e in registry.history(h.base, key)]
        self.assertIn("suspend", actions)


class PairedComparisonReport(unittest.TestCase):
    """Issue 16 in the paired record: the common comparison's report (per-group scores, the largest contributing case
    family and the result without it, repeat variability), sealed case names kept out."""

    def test_paired_json_reports_the_generalization_of_every_challenger(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        record = h.run()
        report = record["report"]
        self.assertEqual(set(report["groups"]), set(record["contenders"]))
        self.assertEqual(report["baseline"], "incumbent")
        challengers = [n for n in record["contenders"] if n != "control"]
        self.assertEqual(set(report["challengers"]), set(challengers))
        for name in challengers:
            entry = report["challengers"][name]
            self.assertIn("largest_family", entry)
            self.assertIn("without_largest_family", entry)
            self.assertIn("noise", report["repeat_variability"][name])
        scored = [c for c in coordinator.load_state(h.run_dir / "final")["decisions"][-1]["cases"] if c["group"]]
        text = json.dumps(report)
        self.assertFalse(any(c["name"] in text for c in scored))  # the scored suites are sealed


def six_solvers(test: unittest.TestCase, *sets: str) -> tuple[Paired, dict]:
    """An incumbent, one older eligible version and a suspended one with a witness (one registry regression case);
    the mocked tracks nominate four improved candidates: the control, four nominees and one historical version."""
    h = Paired(test, sets=list(sets))
    shas = {"old": h.seed_incumbent("old")}
    shas["bad"] = h.seed_incumbent("bad")
    shas["inc"] = h.seed_incumbent("inc")
    key = registry.key_of(h.problem, h.base)
    witness = Case("bad-witness", h.variant("bad-witness"), 5, PUBLIC)
    registry.suspend(h.base, key, shas["bad"], why="confirmed infeasible answer", witnesses=[witness])
    h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0, "gpt-author-m1-h": 11.5, "old": 10.0}
    return h, shas


def finalize_with(h: Paired, seconds_left: float, ran: set | None = None):
    """Patch paired.finalize: the problem's deadline is `seconds_left` away when finalize starts, and each contender
    costs a flat 100 s (paired.final_need), so the reduction is exact. `ran` collects the contenders that ran a case
    of the common comparison."""
    original = paired.finalize

    def late(problem, run_dir, **kw):
        path = run_dir / "budget.json"
        data = json.loads(path.read_text())
        path.chmod(0o644)
        data["deadline"] = time.time() + seconds_left
        path.write_text(json.dumps(data))

        def evaluate(source, cases, *, slug, python, checker, workers=2, keep=None):
            where = Path(str(keep or ""))
            if ran is not None and where.parent.parent.name == "runs" and where.parent.parent.parent.name == "final":
                ran.add(where.parent.name)
            return h.evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            return original(problem, run_dir, **kw)

    return [mock.patch.object(paired, "finalize", side_effect=late),
            mock.patch.object(paired, "final_need", side_effect=lambda labels, **kw: 100.0 * len(labels))]


class HistoricalCompetitorsReserve(unittest.TestCase):
    """Issue 13: the reserve counts every possible contender of the common comparison, the registry's eligible
    historical versions included, with the required regressions, retries and Docker replay."""

    def test_the_reserve_counts_historical_hashes_required_regressions_retries_and_docker(self):
        h, shas = six_solvers(self, "run.docker=true")
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        self.assertEqual(budget["contenders"]["historical_hashes"], [shas["old"]])  # never the suspended one
        self.assertEqual({k: v for k, v in budget["contenders"].items() if k != "historical_hashes"},
                         {"nominees": 4, "control": 1, "historical": 1, "total": 6})
        estimate = budget["estimate"]
        self.assertEqual((estimate["contenders"], estimate["historical"], estimate["registry_regressions"]), (6, 1, 1))
        self.assertGreater(estimate["retries_s"], 0)
        self.assertGreater(estimate["c5_docker_s"], 0)
        five = paired.final_estimate(h.base, h.problem, contenders=5, measured=budget["incumbent_public_seconds"])
        self.assertGreater(estimate["seconds"], five["seconds"])  # the historical competitor and the regression
        self.assertGreaterEqual(budget["reserve_s"], estimate["seconds"])
        self.assertIn("longest-eligible", budget["reduction_rule"])

    def test_a_six_solver_comparison_runs_whole_when_the_reserve_holds(self):
        h, shas = six_solvers(self)
        record = h.run()
        self.assertEqual(len(record["contenders"]), 6, record["contenders"])
        self.assertIn(f"hist/{shas['old'][:12]}", record["contenders"])
        self.assertEqual(record["reductions"], [])
        self.assertFalse(record["time_check"]["held"])
        self.assertEqual(record["time_check"]["historical_reserved"], 1)
        self.assertTrue(all(row["Q"] is not None for row in record["head_to_head"]))

    def test_short_time_reduces_nominees_then_the_oldest_historical_version_before_validation_opens(self):
        h, shas = six_solvers(self)
        hist = f"hist/{shas['old'][:12]}"
        for seconds, kept in ((380.0, 3), (280.0, 2)):
            with self.subTest(seconds=seconds):
                if seconds != 380.0:
                    h, shas = six_solvers(self)
                ran: set = set()
                patches = finalize_with(h, seconds, ran)
                for patch in patches:
                    patch.start()
                try:
                    record = h.run()
                finally:
                    for patch in patches:
                        patch.stop()
                self.assertEqual(len(record["contenders"]), kept, record["reductions"])
                self.assertIn("control", record["contenders"])
                dropped = [r["dropped"] for r in record["reductions"]]
                gains = {e["name"]: e["development"]["gain"] for e in record["shortlist"]}
                nominees = [d for d in dropped if d in gains]
                self.assertEqual(len(nominees), 3)  # down to one nominee first, the smallest development gain first
                self.assertEqual([gains[d] for d in nominees], sorted(gains[d] for d in nominees))
                survivor = next(c for c in record["contenders"] if c in gains)
                self.assertTrue(all(gains[survivor] >= gains[d] for d in nominees))
                self.assertEqual(hist in dropped, kept == 2)  # then the historical version
                self.assertFalse(record["time_check"]["held"])
                self.assertEqual(ran, {c.replace("/", "-") for c in record["contenders"]})  # dropped ones never ran

    def test_when_even_the_control_and_one_challenger_do_not_fit_the_comparison_holds_unopened(self):
        h, shas = six_solvers(self)
        ran: set = set()
        patches = finalize_with(h, 150.0, ran)
        for patch in patches:
            patch.start()
        try:
            record = h.run()
        finally:
            for patch in patches:
                patch.stop()
        self.assertTrue(record["time_check"]["held"])
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIn("insufficient time", record["outcome"]["why"])
        self.assertEqual(ran, set())  # no contender ran a single case of the comparison
        decision = [d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired"][-1]
        self.assertEqual(decision["suite_ids"], [])  # the suites stay unopened: none retires
        self.assertTrue(decision["suites_not_run"])
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], shas["inc"])  # the eligible incumbent stays
        self.assertIsNone(registry.fallback(h.base, key))  # the fallback chain is separate: not needed here
        self.assertNotIn("fallback", record)

    def test_a_held_first_run_keeps_the_fallback_chain_separate(self):
        h = Paired(self)
        h.values = {"opus-author-m1-h": 12.0}
        patches = finalize_with(h, 650.0)  # 600 s are the fallback chain's own reserve: 50 s for the comparison
        for patch in patches:
            patch.start()
        try:
            record = h.run()
        finally:
            for patch in patches:
                patch.stop()
        self.assertEqual(record["time_check"]["fallback_reserve_s"], 600.0)
        self.assertTrue(record["time_check"]["held"])
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertEqual(record["fallback"]["tier"], "fallback")  # decision 3 still designates a solver
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.fallback(h.base, key)["sha256"], record["fallback"]["sha256"])


def finalize_sets(extra: list[str], *, code: dict | None = None, ran: set | None = None, h: Paired | None = None):
    """Patch paired.finalize: the finalize process gets `extra` --set items on top of the launch's (a setting changed
    between development and finalization), and, with `code`, a different code revision."""
    original = paired.finalize

    def changed(problem, run_dir, **kw):
        kw["sets"] = list(kw.get("sets") or []) + list(extra)
        patches = []
        if code is not None:
            patches.append(mock.patch.object(config, "code_revision", side_effect=lambda *a, **k: dict(code)))
        if ran is not None:
            def evaluate(source, cases, *, slug, python, checker, workers=2, keep=None):
                where = Path(str(keep or ""))
                if where.parent.parent.name == "runs" and where.parent.parent.parent.name == "final":
                    ran.add(where.parent.name)
                return h.evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)
            patches.append(mock.patch.object(engine, "evaluate", side_effect=evaluate))
        for patch in patches:
            patch.start()
        try:
            return original(problem, run_dir, **kw)
        finally:
            for patch in patches:
                patch.stop()

    return mock.patch.object(paired, "finalize", side_effect=changed)


class FrozenProtocol(unittest.TestCase):
    """Issue 14: the resolved evaluation protocol is saved at launch; finalize uses it, or holds with a difference
    report when the code (or anything the saved settings cannot restore) changed."""

    def test_the_protocol_is_frozen_read_only_at_launch(self):
        h = Paired(self, sets=["selection.repeats=2", "paired.audit=hold-missing"])
        h.seed_incumbent("inc")
        pin, budget = paired.prepare(h.base, h.problem, h.run_dir, python=algo_python(), log=lambda m: None)
        path = h.run_dir / "protocol.json"
        protocol = json.loads(path.read_text())
        self.assertFalse(os.access(path, os.W_OK))
        self.assertEqual(protocol["digest"], config.protocol_digest(protocol))
        self.assertEqual(budget["protocol_digest"], protocol["digest"])
        self.assertEqual(protocol["selection"]["weights"], {"ordinary": 0.7, "adversarial": 0.3})
        self.assertEqual((protocol["selection"]["min_gain"], protocol["selection"]["repeats"],
                          protocol["selection"]["retries"]), (2e-4, 2, 1))
        self.assertEqual((protocol["selection"]["min_ordinary"], protocol["selection"]["min_adversarial"]), (3, 2))
        self.assertEqual(protocol["suites"], {"validation_min": 3, "adversarial_min": 2, "final_min": 2, "final_typical": 1})
        self.assertEqual((protocol["review"]["audit"], protocol["review"]["cross_reviewer"]), ("hold-missing", "opposite"))
        self.assertEqual(protocol["review"]["experiment"], pin["experiment"]["id"])
        self.assertEqual(protocol["limits"]["time_limits"], {c.name: c.time_limit for c in h.problem.public})
        self.assertEqual(protocol["limits"]["memory_mb"], 4096)
        self.assertEqual(protocol["code"]["digest"], config.code_revision()["digest"])
        again = paired.freeze_protocol(h.settings(None), h.problem, h.run_dir)  # written once
        self.assertEqual(again["time"], protocol["time"])

    def test_a_setting_changed_before_finalize_is_reported_and_the_saved_protocol_is_used(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}  # a 10% gain: promoted under the saved min_gain (2e-4), kept under 0.3
        with finalize_sets(["selection.min_gain=0.3"]):
            record = h.run()
        self.assertEqual(record["policy"]["min_gain"], 2e-4)  # the saved protocol, not the changed setting
        self.assertEqual(record["outcome"]["outcome"], "promote", record["outcome"]["why"])
        protocol = record["protocol"]
        self.assertEqual(protocol["applied"], "saved protocol")
        self.assertFalse(protocol["held"])
        self.assertIn({"path": "selection.min_gain", "launch": 0.0002, "now": 0.3}, protocol["differences"])
        self.assertEqual(protocol["unrestorable"], [])
        self.assertEqual(protocol["digest_used"], protocol["digest"])
        decision = [d for d in coordinator.load_state(h.run_dir / "final")["decisions"] if d["kind"] == "paired"][-1]
        self.assertEqual(decision["settings"]["min_gain"], 2e-4)

    def test_a_code_change_holds_finalize_with_a_difference_report(self):
        h = Paired(self)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0}
        ran: set = set()
        with finalize_sets([], code={"digest": "0" * 64, "commit": "f" * 40, "dirty": False}, ran=ran, h=h):
            record = h.run()
        protocol = record["protocol"]
        self.assertTrue(protocol["held"])
        self.assertEqual([d["path"] for d in protocol["unrestorable"]], ["code.digest"])
        self.assertEqual(record["outcome"]["outcome"], "hold")
        self.assertIn("code.digest", record["decision"]["why"])
        self.assertIsNone(record["decision"]["released"])
        self.assertEqual(ran, set())  # nothing ran: the suites stay unopened
        self.assertFalse(coordinator.load_state(h.run_dir / "final").get("decisions"))
        key = registry.key_of(h.problem, h.base)
        self.assertEqual(registry.view(h.base, key)["incumbent"], record["pin"]["sha256"])

    def test_run_all_freezes_the_protocol_at_launch(self):
        from fora import run as runner
        from tests.test_run_sched import data_with, fake_pin, paired_settings, temp_root

        tmp = temp_root(self, "fora-protocol-")
        data = data_with(tmp, ["p1"])
        settings = paired_settings(tmp, "paired.compute_minutes=300", "paired.final_minutes=1")
        with mock.patch.object(paired, "pin_incumbent", side_effect=fake_pin), \
                mock.patch.object(runner, "run_coordinator", lambda *a, **k: 0), \
                mock.patch.object(paired, "_run_finalize_process", lambda *a, **k: 0), mock.patch.object(runner, "_say"):
            paired.run_all(["p1"], root=tmp, settings=settings, python="py", data=str(data), sets=["selection.repeats=3"],
                           concurrency=2, stamp="S1")
        folder = tmp / "runs" / "p1" / "S1"
        protocol = json.loads((folder / "protocol.json").read_text())
        budget = json.loads((folder / "budget.json").read_text())
        self.assertEqual(protocol["sets"], ["selection.repeats=3"])
        self.assertLessEqual(protocol["time"], budget["declared"])
        self.assertEqual(budget["protocol_digest"], protocol["digest"])


if __name__ == "__main__":
    unittest.main()
