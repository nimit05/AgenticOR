"""Required regression evidence (issue 07 of the FrontierOR issue register), offline: temporary registries,
the coordinator harness (tests.test_coord_flow.Harness) and the paired fixture (tests.test_paired.Paired) with a fake
engine and fake models, Docker faked where its evidence matters.

    starter/.venv/bin/python -B -m unittest tests.test_required_evidence -v

07  The regression index is sealed apart from it (count and digest of inputs, witnesses and checker versions). A
    corrupt, truncated or removed populated index HOLDS the required list, a recheck, a rollback and a qualification;
    a verifiably empty store does not; an index written before the seal needs the idempotent backfill
    (`python -m fora.registry seal-regressions [--dry-run]`). One required list keyed by canonical content runs in a
    recheck (a same-name case is never dropped), in the paired comparison, in C5 natively and in Docker, and in the
    paired run's automatic rollback: the same input digests on every path.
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

from fora import config, coordinator, docker_gate, engine, paired, registry, suites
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
        """Each contender's regression inputs in the common comparison (its first full-limit attempt)."""
        out = {}
        for tag, cases, keep, _ in h.calls:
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
        recheck = [cases for tag, cases, keep, _ in h.calls if tag == "old" and not keep]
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


if __name__ == "__main__":
    unittest.main()
