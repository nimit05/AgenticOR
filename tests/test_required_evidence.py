"""Required regression evidence (issues 07 and 18 of the FrontierOR issue register), offline: temporary registries,
the coordinator harness (tests.test_coord_flow.Harness) and the paired fixture (tests.test_paired.Paired) with a fake
engine and fake models, Docker faked where its evidence matters.

    starter/.venv/bin/python -B -m unittest tests.test_required_evidence -v

07  The regression index is sealed apart from it (count and digest of inputs, witnesses and checker versions). A
    corrupt, truncated or removed populated index HOLDS the required list, a recheck, a rollback and a qualification;
    a verifiably empty store does not; an index written before the seal needs the idempotent backfill
    (`python -m fora.registry seal-regressions [--dry-run]`). One required list keyed by canonical content runs in a
    recheck (a same-name case is never dropped), in the paired comparison, in C5 natively and in Docker, and in the
    paired run's automatic rollback: the same input digests on every path.
18  The registry's regressions of the specification join each development kit at preparation and at resume, before
    C1, deduplicated by content, local cases kept; a failure on one is routed to A2 (an implementation defect) or A1
    (a formulation defect), repaired and replayed; a resume adds nothing twice; none is ever a scored or sealed case.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import config, coordinator, docker_gate, engine, paired, registry, required, suites
from fora import release as releases
from fora.types import OK, REGRESSION, REVISE, VALIDATION, Case, Finding, Kit, Report, Review, RunResult
from tests.support import algo_python, toy_problem
from tests.test_coord_flow import Harness
from tests.test_paired import NAMES, Paired, tag_of

SOLVER = "# TAG:target\ndef solve(instance, time_limit_s):\n    return {'objective_value': 0, 'chosen': []}\n"


def instance(problem, shift: int, *, reverse: bool = False) -> dict:
    """A distinct copy of the toy problem's large public instance (`reverse`: the same input, keys re-ordered)."""
    data = json.loads(Path(problem.public[-1].path).read_text())
    data["capacity"] += shift
    return dict(reversed(list(data.items()))) if reverse else data


def witnessed(folder: Path, name: str, data: dict, *, file: str | None = None) -> Case:
    """A known-feasible regression case with its feasible solution, as A5 or A6 keep one."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{file or name}.json"
    path.write_text(json.dumps(data))
    witness = folder / f"{file or name}.witness.json"
    witness.write_text(json.dumps({"objective_value": 1.0, "chosen": []}))
    return Case(name, str(path), 5, REGRESSION, expected={"feasible": True, "witness": str(witness),
                                                          "witness_objective": 1.0, "why": "a kept counterexample"})


def restored(settings, problem, folder: Path, count: int, *, shift: int = 0) -> list[str]:
    """A registry regression suite built like the restored real ones (registry/*/*/regression/cases.json): migrated
    A6 defeats with a checker-verified feasible solution, failed by an earlier hash. Returns the row names."""
    key = registry.key_of(problem, settings)
    rows = []
    for k in range(count):
        case = witnessed(folder / problem.slug, f"block-adv-train-{problem.slug}-{k}", instance(problem, 1000 + shift + k))
        expected = dict(case.expected) | {"objective": None, "defeat": "failed", "class": "infeasible",
                                          "blocking": True, "source": "A6",
                                          "why": f"restored regression: {case.name} failed by {'e' * 12}"}
        rows.append({"name": case.name, "path": case.path, "time_limit": 5, "kind": "regression", "expected": expected,
                     "registry": {"checker": registry.checker_digest(problem), "origin": {"run": "old/run"},
                                  "verified": {"ok": True, "by": "the published checker", "status": "ok"}}})
    result = registry.add_regressions(settings, key, rows, failed_by="e" * 64, why="migrated: unresolved blocking "
                                      "failures", actor="migration")
    assert len(result["added"]) == count, result
    return list(result["added"])


def contents(cases) -> list[str]:
    """The canonical input digests of `cases`, sorted (each once per execution)."""
    return sorted(suites.hashes(c.path)[0] for c in cases)


def regressions_run(cases) -> list[str]:
    return contents([c for c in cases if c.kind == REGRESSION])


class Recorder(Paired):
    """The paired fixture, recording every evaluation (tag, cases, folder, report) and the repair requests; each track
    gets its own A5 regression cases (`track_regression`); `fail_exact` fails cases for one exact TAG only."""

    def __init__(self, test, **kw):
        self.calls: list[tuple[str, list[Case], str, Report]] = []
        self.track_regression: dict[str, list[Case]] = {}
        self.fail_exact: dict[str, set] = {}
        self.repairs: list[tuple] = []
        self.replays: list[tuple[str, list[Case]]] = []
        super().__init__(test, **kw)

    def evaluate(self, source, cases, *, slug, python, checker, workers=2, keep=None):
        report = super().evaluate(source, cases, slug=slug, python=python, checker=checker, workers=workers, keep=keep)
        bad = self.fail_exact.get(tag_of(source)) or set()
        if bad:
            report = Report([replace(r, status="infeasible", message="Infeasible: weight", objective=None, solution=None)
                             if r.case in bad else r for r in report.results])
        self.calls.append((tag_of(source), list(cases), str(keep or ""), report))
        return report

    def prepare(self, problem, ctx):
        ctx.ask("a5:verifier", [{"role": "user", "content": "kit"}])
        return replace(self.kit, regression=list(self.track_regression.get(ctx.run_dir.name, [])))

    def repair(self, problem, f, cand, rev, ctx, report=None, gate=()):
        self.repairs.append((cand, rev, report))
        return super().repair(problem, f, cand, rev, ctx, report=report, gate=gate)

    def replay(self, problem, source, cases=None, *, root, keep=None, log=print):
        self.replays.append((tag_of(source), list(cases or [])))
        return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="feasible", objective=10.0, claimed=10.0,
                                 seconds=1.0, limit=c.time_limit, checked=True) for c in cases or []])

    def prepared(self, problem) -> None:
        """Pin and budget a paired run of `problem` (no track has run yet)."""
        self.problem = problem
        self.run_dir = self.tmp / "runs" / problem.slug / "R1"
        self.pin, self.budget = paired.prepare(self.base, problem, self.run_dir, python=algo_python(), log=lambda m: None)

    def first(self, track: str, label: str) -> tuple[str, list[Case], Report]:
        """The first evaluation of `track` whose folder ends with `label` (e.g. C1-1)."""
        for tag, cases, keep, report in self.calls:
            if keep.startswith(str(self.run_dir / track) + "/") and keep.endswith("/" + label):
                return tag, cases, report
        raise AssertionError(f"no {label} evaluation in {track}: {[k for _, _, k, _ in self.calls]}")


# ------------------------------------------------------------------------------------------------- issue 07


class SealedEvidenceTests(unittest.TestCase):
    """Issue 07 (a): a corrupt, truncated or removed populated index holds; a verified empty store does not."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-evidence-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.settings = config.load()
        self.settings.root = self.tmp
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.names = restored(self.settings, self.problem, self.tmp / "material", 2)
        self.folder = registry.home(self.settings, self.key)
        self.index = self.folder / "regression" / "cases.json"
        self.good = self.index.read_bytes()
        # an earlier eligible version (a rollback target) and an archived candidate awaiting qualification
        self.text = SOLVER
        self.sha = registry.save_record(self.settings, self.key, self.text.encode(), info={})["sha256"]
        registry.add_eligible(self.settings, self.key, self.sha, why="an earlier verified version")
        self.archived = SOLVER.replace("target", "archived")
        registry.import_candidate(self.settings, self.key, self.archived.encode(), provenance={
            "source": "submission 2", "label": "submission 2",
            "authorship": registry._authorship(["gpt-6.3-astra"], ["its call records"])})

    def test_limit_and_expectation_drift_invalidates_existing_snapshot(self):
        snap = registry.snapshot(self.settings, {self.problem.slug: self.key})
        for k, value in (("time_limit", 600), ("feasible", False), ("witness_objective", -42)):
            with self.subTest(k=k):
                rows = json.loads(self.good)
                target = rows[0] if k == "time_limit" else rows[0]["expected"]
                target[k] = value
                self.index.write_text(json.dumps(rows))
                self.assertFalse(registry.regression_evidence(self.settings, self.key)["ok"])
                self.assertTrue(registry.stale(self.settings, snap))
        self.index.write_bytes(self.good)

    def test_legacy_seal_upgrade_is_explicit_and_idempotent(self):
        path = self.folder / registry.REGRESSION_SEAL
        legacy = json.loads(path.read_text())
        legacy["version"] = 1
        legacy["entries"] = [{k: e[k] for k in ("canonical", "content", "witness", "name", "checker")}
                             for e in legacy["entries"]]
        legacy["digest"] = registry._seal_digest(legacy["entries"], 1)
        path.write_text(json.dumps(legacy))
        self.assertEqual(registry.seal_regressions(self.settings, dry_run=True)[0]["action"], "would seal")
        self.assertEqual(json.loads(path.read_text())["version"], 1)
        self.assertEqual(registry.seal_regressions(self.settings)[0]["action"], "sealed")
        self.assertEqual(json.loads(path.read_text())["version"], 2)
        self.assertEqual(registry.seal_regressions(self.settings)[0]["action"], "nothing to do")

    def run_recheck(self):
        ran = []

        def evaluate(source, cases, **kw):
            ran.append(list(cases))
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="feasible", objective=1.0,
                                     claimed=1.0, seconds=0.1, limit=c.time_limit, checked=True) for c in cases])

        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            check = releases.recheck(self.settings, self.problem.slug, self.problem, algo_python(), self.text)
        return check, ran

    def test_a_populated_index_is_sealed_apart_from_it(self):
        found = registry.regression_evidence(self.settings, self.key)
        self.assertEqual((found["state"], found["ok"], found["count"], found["index"]), ("verified", True, 2, 2))
        seal = json.loads((self.folder / registry.REGRESSION_SEAL).read_text())
        self.assertEqual(seal["count"], 2)  # outside regression/: removing that folder cannot remove the seal
        self.assertTrue(all(e["content"] and e["witness"] and e["checker"] for e in seal["entries"]))
        check, ran = self.run_recheck()
        self.assertTrue(check["ok"], check)
        self.assertEqual(sorted(check["regression_cases"]), sorted(self.names))

    def test_a_corrupt_truncated_or_removed_index_holds_every_path(self):
        damages = {"corrupt": lambda: self.index.write_bytes(b"{not json"),
                   "truncated": lambda: self.index.write_bytes(self.good[:len(self.good) // 2]),
                   "truncated to an empty list": lambda: self.index.write_text("[]"),
                   "truncated to one row": lambda: self.index.write_text(json.dumps(json.loads(self.good)[:1])),
                   "removed": lambda: self.index.unlink()}
        for what, damage in damages.items():
            with self.subTest(damage=what):
                damage()
                self.assertEqual(registry.view(self.settings, self.key)["regression"], 2)  # never "0 required"
                _, record = coordinator.required_regressions(self.problem, self.settings, [])
                self.assertTrue(record["problems"], record)
                check, ran = self.run_recheck()
                self.assertFalse(check["ok"])
                self.assertTrue(check["held"])
                self.assertEqual(ran, [])  # held before anything runs
                # a recheck that agrees with what the damaged index shows is refused anyway
                shown = registry.regression_rows(self.settings, self.key)
                forged = {"ok": True, "sha256": self.sha, "regression": len(shown),
                          "regression_cases": [r["name"] for r in shown]}
                token = registry.view(self.settings, self.key)["token"]
                with self.assertRaises(registry.Refused):
                    registry.rollback(self.settings, self.key, self.sha, expected=token, recheck=forged, why="back")
                with self.assertRaises(registry.Refused):
                    registry.qualify(self.settings, self.key, releases.sha256(self.archived),
                                     recheck=forged | {"sha256": releases.sha256(self.archived)}, why="qualify")
                self.assertIsNone(registry.view(self.settings, self.key)["incumbent"])
                found = registry.regression_evidence(self.settings, self.key)
                self.assertFalse(found["ok"], found)
                self.assertIn(found["state"], ("corrupt", "missing", "inconsistent"))
                self.index.write_bytes(self.good)
        self.assertTrue(registry.regression_evidence(self.settings, self.key)["ok"])  # restored: verified again

    def test_a_verified_empty_store_does_not_hold(self):
        other = replace(self.problem, slug="toyknap-empty")
        key = registry.key_of(other, self.settings)
        found = registry.regression_evidence(self.settings, key)
        self.assertEqual((found["state"], found["ok"], found["count"]), ("empty", True, 0))
        cases, record = coordinator.required_regressions(other, self.settings, [])
        self.assertEqual((cases, record["problems"]), ((), []))

    def test_a_damaged_index_is_never_overwritten_by_a_later_addition(self):
        self.index.write_bytes(b"{not json")
        added = restored(self.settings, self.problem, self.tmp / "later", 1, shift=50)
        self.assertEqual(len(added), 1)
        aside = list((self.folder / "regression").glob(registry.DAMAGED + "*"))
        self.assertEqual([p.read_bytes() for p in aside], [b"{not json"])  # kept for restoration
        found = registry.regression_evidence(self.settings, self.key)
        self.assertEqual((found["state"], found["ok"], found["count"]), ("inconsistent", False, 3))
        self.assertTrue(any("lacks 2 of 3 sealed" in p for p in found["problems"]), found["problems"])

    def test_an_index_written_before_the_seal_needs_the_idempotent_backfill(self):
        (self.folder / registry.REGRESSION_SEAL).unlink()  # what every registry written before issue 07 holds
        found = registry.regression_evidence(self.settings, self.key)
        self.assertEqual((found["state"], found["ok"]), ("needs-backfill", False))
        self.assertIn(registry.SEAL_COMMAND, found["problems"][0])
        self.assertTrue(coordinator.required_regressions(self.problem, self.settings, [])[1]["problems"])
        accepting = config.load(overrides={"registry": {"unsealed_regressions": "accept"}})
        accepting.root = self.tmp
        self.assertTrue(registry.regression_evidence(accepting, self.key)["ok"])  # the operator's explicit choice

        def cli(*args) -> list[dict]:
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"FORA_REGISTRY": str(registry.location(self.settings))}), \
                    contextlib.redirect_stdout(out):
                registry.main(["seal-regressions", *args])
            return [r for r in json.loads(out.getvalue()) if r["key_id"] == self.folder.name]

        self.assertEqual(cli("--dry-run")[0]["action"], "would seal")
        self.assertFalse((self.folder / registry.REGRESSION_SEAL).exists())  # a dry run writes nothing
        sealed = cli()[0]
        self.assertEqual((sealed["action"], sealed["sealed"]), ("sealed", 2))
        self.assertEqual(registry.regression_evidence(self.settings, self.key)["state"], "verified")
        before = (self.folder / registry.REGRESSION_SEAL).read_bytes()
        self.assertEqual(cli()[0]["action"], "nothing to do")  # idempotent
        self.assertEqual((self.folder / registry.REGRESSION_SEAL).read_bytes(), before)
        # an unsealed index that lost a case the history recorded is never sealed as it is
        (self.folder / registry.REGRESSION_SEAL).unlink()
        self.index.write_text(json.dumps(json.loads(self.good)[:1]))
        refused = cli()[0]
        self.assertEqual((refused["action"], refused["state"]), ("refused", "inconsistent"))
        self.assertFalse((self.folder / registry.REGRESSION_SEAL).exists())


class RecheckByContentTests(unittest.TestCase):
    """Issue 07 (c): a rollback's recheck builds its list by canonical content: a kit case is never dropped because a
    registry input has its name; with the list given, exactly that list runs."""

    def test_a_kit_case_named_like_a_registry_case_still_runs(self):
        tmp = Path(tempfile.mkdtemp(prefix="fora-recheck-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        settings = config.load()
        settings.root = tmp
        problem = toy_problem()
        name = restored(settings, problem, tmp / "material", 1)[0]
        clash = witnessed(tmp / "kit", name, instance(problem, 7))  # same name, other content
        ran = []

        def evaluate(source, cases, **kw):
            ran.append(list(cases))
            return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="feasible", objective=1.0,
                                     claimed=1.0, seconds=0.1, limit=c.time_limit, checked=True) for c in cases])

        registry_input = registry.regression_cases(settings, registry.key_of(problem, settings))[0]
        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            check = releases.recheck(settings, problem.slug, problem, algo_python(), SOLVER, extra=[clash])
        self.assertTrue(check["ok"], check)
        self.assertEqual(regressions_run(ran[0]), contents([clash, registry_input]))  # both inputs run
        self.assertEqual(len({c.name for c in ran[0]}), len(ran[0]))  # unique ids
        required = coordinator.required_regressions(problem, settings, [("kit", Kit([], "", [], [], [clash]))])
        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            given = releases.recheck(settings, problem.slug, problem, algo_python(), SOLVER, required=required)
        self.assertEqual([c.name for c in ran[1] if c.kind == REGRESSION], [c.name for c in required[0]])
        self.assertEqual(given["inputs"], contents(required[0]))


class FrozenListTests(unittest.TestCase):
    """Task 6 (bullet 1): the required list freezes each case's canonical input and witness digests, id, expectation,
    checker version and limit; every path that runs it rehashes at execution (before and after the replay) and
    verifies the executed set. A file replaced with valid JSON, readable but modified bytes, cases swapped at a constant
    count, a changed or unavailable witness, a changed expectation or limit, a case without a result and a damaged
    index all HOLD (nothing suspended on them); the unchanged list runs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-frozen-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.settings = config.load()
        self.settings.root = self.tmp
        self.problem = toy_problem()
        self.registry_names = restored(self.settings, self.problem, self.tmp / "material", 1)
        self.a = witnessed(self.tmp / "kit", "kit-a", instance(self.problem, 11))
        self.b = witnessed(self.tmp / "kit", "kit-b", instance(self.problem, 22))
        self.reserved = {c.name for c in self.problem.public}
        self.frozen = coordinator.required_regressions(self.problem, self.settings,
                                                       [("kit", Kit([], "", [], [], [self.a, self.b]))],
                                                       reserved=self.reserved)
        self.assertEqual(self.frozen[1]["problems"], [])
        self.ran: list[list[Case]] = []

    def evaluate(self, source, cases, **kw):
        self.ran.append(list(cases))
        return Report([RunResult(case=c.name, kind=c.kind, status=OK, message="feasible", objective=1.0,
                                 claimed=1.0, seconds=0.1, limit=c.time_limit, checked=True) for c in cases])

    def rebuilt(self) -> tuple:
        return coordinator.required_regressions(self.problem, self.settings, [], reserved=self.reserved, base=self.frozen)

    def recheck(self, evaluate=None) -> dict:
        with mock.patch.object(engine, "evaluate", side_effect=evaluate or self.evaluate):
            return releases.recheck(self.settings, self.problem.slug, self.problem, algo_python(), SOLVER,
                                    required=self.frozen)

    def assert_held(self, why: str) -> None:
        """The refreshed list records `why`; the recheck holds before anything runs and suspends on nothing."""
        _, record = self.rebuilt()
        self.assertTrue(any(why in p for p in record["problems"]), record["problems"])
        self.ran.clear()
        check = self.recheck()
        self.assertFalse(check["ok"])
        self.assertTrue(any(why in p for p in check["held"]), check["held"])
        self.assertEqual((self.ran, check["failed"]), ([], []))

    def test_the_record_freezes_every_field_and_the_unchanged_list_runs(self):
        cases, record = self.frozen
        self.assertEqual((record["version"], record["count"]), (required.VERSION, 3))
        for entry in record["cases"]:
            self.assertTrue(all(k in entry for k in required.FROZEN), entry)
            self.assertTrue(entry["input"] and entry["witness"] and entry["feasible"] is True, entry)
        self.assertEqual(required.verify(cases, record), [])
        self.assertEqual(self.rebuilt()[1]["seal"], record["seal"])  # refreshing an unchanged list changes nothing
        check = self.recheck()
        self.assertTrue(check["ok"], check)
        self.assertEqual(check["required"]["seal"], record["seal"])
        self.assertEqual(regressions_run(self.ran[0]), contents(cases))

    def test_a_file_replaced_with_valid_json_after_freezing_holds(self):
        Path(self.a.path).write_text(json.dumps(instance(self.problem, 99)))
        self.assert_held("kit-a: its input content changed")

    def test_readable_but_modified_bytes_hold(self):
        Path(self.a.path).write_text(json.dumps(instance(self.problem, 11, reverse=True)))  # same canonical content
        self.assert_held("kit-a: its input bytes changed")

    def test_cases_swapped_at_a_constant_count_hold(self):
        a, b = Path(self.a.path), Path(self.b.path)
        first, second = a.read_bytes(), b.read_bytes()
        a.write_bytes(second)
        b.write_bytes(first)
        self.assert_held("kit-b: its input content changed")
        cases, record = self.frozen  # another case in place of a frozen one, at the same count
        other = witnessed(self.tmp / "kit", "kit-c", instance(self.problem, 33))
        problems = required.verify([*[c for c in cases if c.name != "kit-b"], other], record)
        self.assertTrue(any("executed required set differs" in p for p in problems), problems)

    def test_a_changed_or_unavailable_witness_holds(self):
        witness = Path(self.a.expected["witness"])
        witness.write_text(json.dumps({"objective_value": 2.0, "chosen": [1]}))
        self.assert_held("kit-a: its expected result changed")
        witness.unlink()
        self.assert_held("kit-a: its expected result")
        _, record = self.rebuilt()
        self.assertTrue(any("is unavailable" in p for p in record["problems"]), record["problems"])

    def test_a_changed_expectation_checker_or_limit_is_drift(self):
        cases, record = self.frozen
        for what, change in {"time limit": lambda c: replace(c, time_limit=c.time_limit - 1),
                             "feasible": lambda c: replace(c, expected=dict(c.expected, feasible=None)),
                             "witness objective": lambda c: replace(c, expected=dict(c.expected, witness_objective=9.0)),
                             "checker": lambda c: replace(c, expected=dict(c.expected, checker="another"))}.items():
            with self.subTest(what):
                changed = [change(c) if c.name == "kit-a" else c for c in cases]
                problems = required.verify(changed, record)
                self.assertTrue(any(f"kit-a: its {what} changed" in p for p in problems), problems)
        edited = dict(record, cases=[dict(e, time_limit=1) for e in record["cases"]])  # the record edited, not the cases
        self.assertTrue(any("its own seal" in p for p in required.verify(cases, edited)))

    def test_an_input_rewritten_during_the_replay_or_a_case_without_a_result_holds(self):
        def rewriting(source, cases, **kw):
            Path(self.a.path).write_text(json.dumps(instance(self.problem, 77)))
            return self.evaluate(source, cases, **kw)

        good = Path(self.a.path).read_bytes()
        check = self.recheck(rewriting)
        self.assertFalse(check["ok"])
        self.assertTrue(any("kit-a: its input content changed" in p for p in check["held"]), check["held"])
        self.assertEqual(check["failed"], [])  # a changed test is never a solver failure
        Path(self.a.path).write_bytes(good)

        def dropping(source, cases, **kw):
            return Report([r for r in self.evaluate(source, cases, **kw).results if r.case != "kit-b"])

        check = self.recheck(dropping)
        self.assertFalse(check["ok"])
        self.assertTrue(any("no result in the run" in p and "kit-b" in p for p in check["held"]), check["held"])
        self.assertTrue(self.recheck()["ok"])  # restored: the frozen list runs again

    def test_a_damaged_index_holds_the_frozen_list(self):
        index = registry.home(self.settings, registry.key_of(self.problem, self.settings)) / "regression" / "cases.json"
        good = index.read_bytes()
        index.write_bytes(b"{not json")
        self.assert_held("registry regression")
        index.write_bytes(good)
        self.assertTrue(self.recheck()["ok"])


class DuplicateInputTests(unittest.TestCase):
    """Task 6 (bullet 2): identical inputs under different names keep every source, the strongest verified expectation
    and the stricter limit; a limit shortened after freezing holds; same-name, different-content collisions are
    resolved once; contradictory evidence holds for investigation; a verified empty list is not a lost one."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-duplicates-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.settings = config.load()
        self.settings.root = self.tmp
        self.problem = toy_problem()
        self.reserved = {c.name for c in self.problem.public}

    def build(self, *kits, base=None) -> tuple:
        return coordinator.required_regressions(self.problem, self.settings,
                                                [(f"kit{i}", Kit([], "", [], [], list(k))) for i, k in enumerate(kits)],
                                                reserved=self.reserved, base=base)

    def plain(self, name: str, data: dict, limit: int, **expected) -> Case:
        path = self.tmp / "plain" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return Case(name, str(path), limit, REGRESSION, expected=expected or None)

    def test_identical_inputs_keep_every_source_the_strongest_expectation_and_the_stricter_limit(self):
        data = instance(self.problem, 5)
        loose = self.plain("dup-loose", data, 10)  # no expectation, a 10 s limit
        unwitnessed = self.plain("dup-feasible", dict(reversed(list(data.items()))), 8, feasible=True)
        strong = replace(witnessed(self.tmp / "w", "dup-witnessed", data), time_limit=3)
        cases, record = self.build([loose], [unwitnessed, strong])
        self.assertEqual(len(cases), 1)
        entry, case = record["cases"][0], cases[0]
        self.assertEqual((case.name, entry["sources"]), ("dup-loose", ["kit0:dup-loose", "kit1:dup-feasible",
                                                                       "kit1:dup-witnessed"]))
        self.assertEqual((case.expected["feasible"], case.expected["witness"]), (True, strong.expected["witness"]))
        self.assertEqual((case.time_limit, entry["time_limit"], entry["witness"]),
                         (3, 3, required._file_sha(strong.expected["witness"])))
        self.assertEqual(record["problems"], [])
        self.assertEqual(required.verify(cases, record), [])

    def test_a_duplicates_limit_shortened_after_freezing_holds(self):
        restored(self.settings, self.problem, self.tmp / "material", 1)
        row = registry.regression_rows(self.settings, registry.key_of(self.problem, self.settings))[0]
        kit = witnessed(self.tmp / "kit", "kit-dup", json.loads(Path(row["path"]).read_text()))  # the registry's input
        frozen = self.build([kit])
        self.assertEqual((frozen[1]["count"], frozen[1]["problems"]), (1, []))
        self.assertEqual(frozen[0][0].time_limit, 5)
        index = registry.home(self.settings, registry.key_of(self.problem, self.settings)) / "regression" / "cases.json"
        rows = json.loads(index.read_text())
        key = registry.key_of(self.problem, self.settings)
        snap = registry.snapshot(self.settings, {self.problem.slug: key})
        result = registry.add_regressions(self.settings, key, [dict(rows[0], time_limit=2)])
        self.assertEqual(result["updated"], [rows[0]["name"]])
        self.assertTrue(registry.stale(self.settings, snap))
        self.assertEqual(registry.regression_evidence(self.settings, key)["state"], "verified")
        _, record = self.build(base=frozen)
        self.assertTrue(any("requires 2 s, stricter than the frozen list's 5 s" in p for p in record["problems"]),
                        record["problems"])
        ran = []
        with mock.patch.object(engine, "evaluate", side_effect=lambda source, cases, **kw: ran.append(cases)):
            check = releases.recheck(self.settings, self.problem.slug, self.problem, algo_python(), SOLVER,
                                     required=frozen)
        self.assertFalse(check["ok"])
        self.assertTrue(any("stricter" in p for p in check["held"]), check["held"])
        self.assertEqual(ran, [])
        fresh, record = self.build([kit])  # a list built now takes the stricter limit
        self.assertEqual((fresh[0].time_limit, record["problems"]), (2, []))

    def test_duplicate_conflicting_evidence_holds(self):
        key = registry.key_of(self.problem, self.settings)
        case = self.plain("a", instance(self.problem, 3), 60, feasible=True)
        registry.add_regressions(self.settings, key, [case])
        registry.add_regressions(self.settings, key, [replace(case, time_limit=5, expected={"feasible": False})])
        self.assertFalse(registry.regression_evidence(self.settings, key)["ok"])
        cases, record = self.build()
        self.assertEqual(cases[0].time_limit, 5)
        self.assertIn("contradictory", str(record["problems"]))

    def test_same_name_different_content_is_resolved_once(self):
        first = self.plain("clash", instance(self.problem, 1), 5)
        second = self.plain("clash-2", instance(self.problem, 2), 5)
        second = replace(second, name="clash")
        frozen = self.build([first], [second])
        self.assertEqual([c.name for c in frozen[0]], ["clash", f"clash~{frozen[1]['cases'][1]['content'][:8]}"])
        again = self.build([second], [first], base=frozen)  # the other order later: the same ids, nothing appended
        self.assertEqual(([c.name for c in again[0]], again[1]["problems"]), ([c.name for c in frozen[0]], []))
        self.assertEqual(again[1]["seal"], frozen[1]["seal"])

    def test_contradictory_evidence_holds_for_investigation(self):
        data = instance(self.problem, 9)
        feasible = witnessed(self.tmp / "w", "says-feasible", data)
        infeasible = self.plain("says-infeasible", data, 5, feasible=False)
        _, record = self.build([feasible], [infeasible])
        self.assertTrue(any("contradictory evidence" in p and "held for investigation" in p for p in record["problems"]),
                        record["problems"])

    def test_a_verified_empty_list_is_not_a_lost_one(self):
        empty = self.build()
        self.assertEqual((empty[0], empty[1]["count"], empty[1]["problems"], empty[1]["registry"]["state"]),
                         ((), 0, [], "empty"))
        self.assertEqual(self.build(base=empty)[1]["problems"], [])  # explicitly empty, and verifiably so
        kit = witnessed(self.tmp / "kit", "kept", instance(self.problem, 4))
        frozen = self.build([kit])
        for what, record in {"its entries lost": dict(frozen[1], cases=[]),
                             "its record lost": {},
                             "its count lost": {k: v for k, v in frozen[1].items() if k != "count"}}.items():
            with self.subTest(what):
                _, rebuilt = self.build(base=(frozen[0], record))
                self.assertTrue(any("frozen required list" in p for p in rebuilt["problems"]), rebuilt["problems"])
        _, rebuilt = self.build(base=((), {}))
        self.assertTrue(any("is lost" in p for p in rebuilt["problems"]), rebuilt["problems"])


class PairedRequiredListTests(unittest.TestCase):
    """Issue 07 (b): the paired run's comparison, C5 (natively and in Docker) and its automatic rollback execute the
    same required inputs: a case unique to each track, a registry-only case, one input under two names and one name
    with two contents; each input once."""

    def material(self, h: Recorder) -> dict[str, list[Case]]:
        folder, p = h.tmp / "required-material", h.problem
        same = instance(p, 303)
        kits = {"opus-author": [witnessed(folder, "only-o", instance(p, 11)),
                                witnessed(folder, "shared", instance(p, 101), file="shared-o"),
                                witnessed(folder, "input-c", same, file="input-c-o")],
                "gpt-author": [witnessed(folder, "only-g", instance(p, 22)),
                               witnessed(folder, "shared", instance(p, 202), file="shared-g"),
                               witnessed(folder, "input-c-renamed", instance(p, 303, reverse=True), file="input-c-g")]}
        only = witnessed(folder, "registry-only", instance(p, 404))
        registry.suspend(h.base, registry.key_of(p, h.base), "f" * 64, why="a confirmed failure elsewhere",
                         witnesses=[only])
        h.track_regression = kits
        self.expected = sorted({suites.hashes(c.path)[0] for c in [*kits["opus-author"], *kits["gpt-author"], only]})
        self.assertEqual(len(self.expected), 6)
        self.registry_only = registry.regression_cases(h.base, registry.key_of(p, h.base))[0].name
        return kits

    def comparison_runs(self, h: Recorder) -> dict[str, list[str]]:
        """Each contender's regression inputs in the common comparison (its first full-limit attempt). The suspended
        pin's non-competing reference (finalize 5b, final/runs/reference/) runs the scored cases only: no contender."""
        out = {}
        for tag, cases, keep, _ in h.calls:
            if f"/final/runs/{paired.REFERENCE}/" in keep:
                continue
            if "/final/runs/" in keep and tag not in out and any(c.kind == VALIDATION for c in cases):
                out[tag] = regressions_run(cases)
        return out

    def test_the_automatic_rollback_runs_the_comparisons_list(self):
        h = Recorder(self)
        self.material(h)
        old = h.seed_incumbent("old")
        h.seed_incumbent("inc")
        # the pinned incumbent fails the registry case at its qualification (suspended: no control, no incumbent);
        # every nominee and the older eligible version fail a validation case: no winner, so the registry rolls back
        h.blocked = {"inc": {self.registry_only}, "opus-author": {"opus-author-val-0-d0"},
                     "gpt-author": {"opus-author-val-0-d0"}, "old": {"opus-author-val-0-d0"}}
        record = h.run()
        key = registry.key_of(h.problem, h.base)
        self.assertIsNone(record["control"])
        self.assertEqual(registry.view(h.base, key)["incumbent"], old)  # the automatic rollback happened
        runs = self.comparison_runs(h)
        self.assertIn("old", runs)
        for tag, executed in runs.items():
            self.assertEqual(executed, self.expected, tag)  # each input exactly once, for every contender
        # the rollback's recheck keeps its outputs under rollback/<sha12> (issue 21); older code kept none
        recheck = [cases for tag, cases, keep, _ in h.calls
                   if tag == "old" and (not keep or "/rollback/" in str(keep))]
        self.assertEqual(len(recheck), 1)
        self.assertEqual(regressions_run(recheck[0]), self.expected)  # the rollback's recheck: the same inputs
        required = record["evidence"]["required_regressions"]
        self.assertEqual((required["count"], required["problems"]), (6, []))
        self.assertEqual(sorted(e["content"] for e in required["cases"]), self.expected)
        attached = [json.loads(p.read_text()) for p in sorted((registry.record_dir(h.base, key, old) / "attachments")
                                                               .glob("*rollback-recheck*"))]
        self.assertEqual(attached[-1]["inputs"], self.expected)
        self.assertEqual(attached[-1]["required"]["digest"], required["digest"])  # the comparison's list, ids and all

    def test_the_winner_runs_the_same_inputs_natively_and_in_docker(self):
        h = Recorder(self, sets=["run.docker=true"])
        self.material(h)
        h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0}
        with mock.patch.object(docker_gate, "available", return_value=True), \
                mock.patch.object(docker_gate, "replay", side_effect=h.replay):
            record = h.run()
        self.assertTrue(record["decision"]["released"], record["decision"])
        for tag, executed in self.comparison_runs(h).items():
            self.assertEqual(executed, self.expected, tag)
        native = [cases for _, cases, keep, _ in h.calls if "/final/release/" in keep and keep.endswith("native")]
        self.assertEqual(regressions_run(native[-1]), self.expected)
        self.assertEqual(regressions_run(h.replays[-1][1]), self.expected)  # the same inputs in the image
        required = record["evidence"]["required_regressions"]
        self.assertEqual(sorted(e["content"] for e in required["cases"]), self.expected)
        self.assertEqual(record["release"]["required_regressions"]["digest"], required["digest"])

    def test_a_required_input_rewritten_during_c5_holds_the_winner(self):
        """Task 6 (bullet 1): C5 rehashes the required list after its native run and its Docker replay: an input
        rewritten in between (valid JSON, the same name) holds the winner; nothing is published."""
        h = Recorder(self, sets=["run.docker=true"])
        kits = self.material(h)
        inc = h.seed_incumbent("inc")
        h.values = {"inc-h": 11.0, "opus-author-m1-h": 12.0}
        target = Path(kits["opus-author"][0].path)

        def replay(problem, source, cases=None, **kw):  # the file changes after the native run, during the replay
            target.write_text(json.dumps(instance(h.problem, 999)))
            return h.replay(problem, source, cases, **kw)

        with mock.patch.object(docker_gate, "available", return_value=True), \
                mock.patch.object(docker_gate, "replay", side_effect=replay):
            record = h.run()
        self.assertFalse(record["decision"].get("released"), record["decision"])
        held = " ".join(record["release"].get("hold") or [])
        self.assertIn("only-o: its input content changed", held)
        self.assertEqual(registry.view(h.base, registry.key_of(h.problem, h.base))["incumbent"], inc)


# ------------------------------------------------------------------------------------------------- issue 18


class DevelopmentKitTests(unittest.TestCase):
    """Issue 18: the restored registry regressions reach every author track's development kit before C1."""

    PROBLEMS = {"cordeau-like": 2, "hoffman-like": 3, "wang-like": 2}

    def test_each_track_sees_its_problems_registry_cases_before_c1(self):
        h = Recorder(self)
        problems = {slug: replace(toy_problem(), slug=slug) for slug in self.PROBLEMS}
        names = {slug: restored(h.base, p, h.tmp / "restored", self.PROBLEMS[slug], shift=10 * k)
                 for k, (slug, p) in enumerate(problems.items())}
        by_content = {slug: contents(registry.regression_cases(h.base, registry.key_of(p, h.base)))
                      for slug, p in problems.items()}
        for slug, problem in problems.items():
            h.prepared(problem)
            for track in NAMES:  # empty local kits (A5 kept no regression case)
                state = coordinator.baseline_phase(problem, h.ctx(track))
                _, c1, _ = h.first(track, "C1-1")
                self.assertEqual(sorted(c.name for c in c1 if c.kind == REGRESSION), sorted(names[slug]), (slug, track))
                self.assertEqual(regressions_run(c1), by_content[slug])  # this problem's inputs, no other's
                kit = Kit.from_dict(json.loads((h.run_dir / track / coordinator.KIT).read_text()))
                self.assertEqual(sorted(c.name for c in kit.regression), sorted(names[slug]))
                self.assertEqual(state["registry_regressions"][0]["merged"], sorted(names[slug], key=names[slug].index))

    def test_an_injected_failure_is_repaired_by_a2_and_replayed_on_a_fresh_start(self):
        h = Recorder(self)
        problem = replace(toy_problem(), slug="cordeau-like")
        first, second = restored(h.base, problem, h.tmp / "restored", 2)
        h.prepared(problem)  # a first run: no incumbent, the fresh start only
        self.assertIsNone(h.pin["sha256"])
        h.fail_exact = {"opus-author-m1": {first}}  # A2's first build fails a restored case; its repair does not
        state = coordinator.baseline_phase(problem, h.ctx("opus-author"))
        tag, c1, report = h.first("opus-author", "C1-1")
        self.assertEqual(tag, "opus-author-m1")
        self.assertEqual([r.status for r in report.results if r.case == first], ["infeasible"])
        # the repair request: A2 receives the failing restored case as a confirmed finding with its witness
        self.assertEqual(len(h.repairs), 1)
        failed, review, shown = h.repairs[0]
        finding = next(f for f in review.findings if first in f.observation)
        self.assertEqual((finding.owner, finding.confirmed), ("A2", True))
        self.assertEqual(finding.witness, next(c.path for c in c1 if c.name == first))
        self.assertIn(first, {r.case for r in shown.results if not r.ok})
        # the replay: the repaired candidate reruns C1 with both restored cases and passes them
        tag2, c1b, replayed = h.first("opus-author", "C1-2")
        self.assertEqual(tag2, "opus-author-m1r")
        self.assertEqual({r.case: r.status for r in replayed.results if r.case in (first, second)},
                         {first: OK, second: OK})
        # the new candidate (a new hash) is the frozen baseline; the failing one is not
        frozen = state["baseline"]
        self.assertNotEqual(frozen["id"], failed.id)
        solver = json.loads((h.run_dir / "opus-author" / frozen["path"]).read_text())["solver"]
        new_sha = releases.sha256(engine.compose(solver))
        self.assertNotEqual(new_sha, releases.sha256(engine.compose(failed.solver)))
        self.assertTrue(any(e["event"] == "blocked" and first in e["why"] for e in state["history"]))

    def test_a_formulation_failure_on_a_restored_case_goes_to_a1(self):
        h = Harness(self, overrides={"data": {"gate": 0}})
        name = restored(h.ctx.settings, h.problem, h.tmp / "restored", 1)[0]
        h.reviews["C1"] = [Review("C1", REVISE, "subject", findings=[Finding(
            observation=f"{name} [regression]: the model drops the capacity row (R1)", owner="A1", requirement="R1")],
            feedback={"A1": "restore the capacity constraint"})]
        state = coordinator.baseline_phase(h.problem, h.ctx)
        c1 = h.evaluations[0][1]
        self.assertIn(name, [c.name for c in c1 if c.kind == REGRESSION])  # the restored case ran at C1
        self.assertIn(("revise", 1), h.order)  # routed to A1 first (the model), then A2 builds from it
        self.assertEqual(state["formulation"]["version"], 2)
        self.assertEqual(state["status"], "released")

    def test_resume_adds_no_duplicates_and_discloses_no_sealed_test(self):
        h = Recorder(self)
        problem = replace(toy_problem(), slug="wang-like")
        names = restored(h.base, problem, h.tmp / "restored", 2)
        rows = registry.regression_cases(h.base, registry.key_of(problem, h.base))
        local = witnessed(h.tmp / "kit", "local-a", instance(problem, 77))
        duplicate = witnessed(h.tmp / "kit", "dup-local", dict(reversed(list(json.loads(Path(rows[0].path)
                                                                                         .read_text()).items()))))
        h.track_regression = {"opus-author": [local, duplicate]}
        h.prepared(problem)
        state = coordinator.baseline_phase(problem, h.ctx("opus-author"))
        kit_file = h.run_dir / "opus-author" / coordinator.KIT
        kit = Kit.from_dict(json.loads(kit_file.read_text()))
        self.assertEqual([c.name for c in kit.regression], ["local-a", "dup-local", names[1]])  # local first, by content
        self.assertEqual(state["registry_regressions"][-1]["merged"], [names[1]])
        # resume: a new process for the next phase adds nothing twice
        state = coordinator.improve_phase(problem, h.ctx("opus-author"))
        again = Kit.from_dict(json.loads(kit_file.read_text()))
        self.assertEqual([c.name for c in again.regression][:3], ["local-a", "dup-local", names[1]])
        regression = [c for c in again.regression if (c.expected or {}).get("disclosed")]
        self.assertEqual([c.name for c in regression], [names[1]])
        self.assertEqual(Counter(contents(again.regression)).most_common(1)[0][1], 1)  # no input twice
        self.assertEqual(state["registry_regressions"][-1]["merged"], [])
        # no sealed case: stress unchanged, no suite name or sealed input in the kit, no registry input in any suite
        self.assertEqual([c.name for c in again.stress], [c.name for c in h.kit.stress])
        store = suites.Store.of(h.base, problem.slug, problem)
        frozen = store.snapshot()["suites"].values()
        sealed_names = {row["name"] for s in frozen for row in s["cases"]} | {c.name for c in again.stress}
        self.assertFalse(sealed_names & {c.name for c in again.regression})
        registry_inputs = set(contents(rows))
        self.assertFalse(registry_inputs & {row["exact"] for s in frozen for row in s["cases"]})
        self.assertTrue(all(not s.get("disclosed") for s in frozen))
        # a registry input can never be drawn as a scored case
        drawn = Case("val-regression", rows[1].path, 5, VALIDATION, expected={"feasible": True, "witness_objective": 1.0})
        with self.assertRaises(suites.EmptySuite):
            store.freeze(VALIDATION, [drawn], run=f"{problem.slug}/R1/opus-author", track="opus-author", minimum=1)
        kept, dropped = suites.honest([replace(drawn, expected=dict(drawn.expected, suite_id="v-x"))], store)
        self.assertEqual(kept, [])
        self.assertIn("val-regression", dropped)


if __name__ == "__main__":
    unittest.main()
