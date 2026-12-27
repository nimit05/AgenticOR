"""Amendment P0-2: the shared registry, submission eligibility, the submission builder and the ledger import.
Offline: no model, no Docker (the harness mocks the Docker replay), no upload.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_registry_submission.py' -v
"""

import json
import os
import shutil
import stat
import tempfile
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

from fora import config, coordinator, registry, release, submission
from fora.types import INFEASIBLE, OK
from tests.support import FIXTURES, toy_problem
from tests.test_coord_flow import Harness


def settings_at(root: Path):
    settings = config.load()
    settings.root = root
    return settings


def two_problem_data(root: Path) -> Path:
    """A data folder with the toy fixture twice (toyknap and toyknap2)."""
    data = root / "data-two"
    shutil.copytree(FIXTURES / "problems" / "toyknap", data / "problems" / "toyknap")
    shutil.copytree(FIXTURES / "problems" / "toyknap", data / "problems" / "toyknap2")
    meta = json.loads((data / "problems" / "toyknap2" / "problem.json").read_text())
    (data / "problems" / "toyknap2" / "problem.json").write_text(json.dumps(meta | {"slug": "toyknap2"}))
    return data


def complete(settings, problem, text: str, root: Path, *, docker: str = "pass") -> str:
    """Record `text` with a passing C5 record, Docker evidence and a review, and make it the incumbent."""
    key = registry.key_of(problem, settings)
    sha = registry.sha256(text)
    review = root / f"review-{sha[:8]}" / "C5-1.json"
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(json.dumps({"checkpoint": "C5", "decision": "PASS", "subject": "c1"}))
    c5 = {"sha256": sha, "review": "PASS", "passed": True, "gate": [], "docker": {"status": docker},
          "public": {"tiny_instance": 10.0}, "candidate": "c1"}
    registry.save_record(settings, key, text.encode(), info={"origin": "A2", "candidate": "c1", "run": "toy/r1"},
                         evidence={"release.json": c5, "docker.json": {"status": docker}}, reviews=[review])
    registry.publish(settings, key, sha, expected=registry.view(settings, key)["token"], why="test")
    return sha


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-reg-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)

    def test_location_is_configurable(self):
        self.assertEqual(registry.location(self.settings), self.root / "state" / "registry")
        self.settings.extra["sections"]["registry"] = {"path": str(self.root / "shared")}
        self.assertEqual(registry.location(self.settings), self.root / "shared")
        os.environ[registry.ENV_VAR] = str(self.root / "from-env")
        self.addCleanup(os.environ.pop, registry.ENV_VAR, None)
        self.assertEqual(registry.location(self.settings), self.root / "from-env")

    def test_default_is_the_registry_beside_the_worktree_shared_by_sibling_worktrees(self):
        """Decision 5: with no setting, every worktree under the same parent folder resolves <parent>/registry."""
        self.assertFalse(Path(registry.SHARED_DEFAULT).is_absolute())  # never a hard-coded user path
        parent = self.root / "frontierOR"
        one, two = settings_at(parent / "AgenticOR-five"), settings_at(parent / "AgenticOR-five-mod-d")
        for settings in (one, two):
            settings.extra["sections"]["registry"] = {}  # no [registry] path: the code default applies
        with mock.patch.object(registry, "DEFAULT_PATH", registry.SHARED_DEFAULT):
            self.assertEqual(registry.location(one), parent / "registry-protected")
            self.assertEqual(registry.location(two), parent / "registry-protected")
            # a record saved through one worktree is seen through its sibling
            registry.save_record(one, self.key, b"print('shared')\n", info={"origin": "A2"})
            self.assertIsNotNone(registry.record(two, self.key, registry.sha256(b"print('shared')\n")))
            os.environ[registry.ENV_VAR] = "scratch-registry"  # the override, relative to the worktree root
            self.addCleanup(os.environ.pop, registry.ENV_VAR, None)
            self.assertEqual(registry.location(two), parent / "AgenticOR-five-mod-d" / "scratch-registry")
            os.environ[registry.ENV_VAR] = str(self.root / "absolute")
            self.assertEqual(registry.location(one), self.root / "absolute")

    def test_records_are_immutable_and_keyed_by_spec_checker_environment_and_hash(self):
        entry = registry.save_record(self.settings, self.key, b"print(1)\n", info={"origin": "A2"},
                                     evidence={"note.json": {"x": 1}}, parent={"candidate.json": {"solver": "s"}})
        folder = registry.record_dir(self.settings, self.key, entry["sha256"])
        self.assertEqual(folder.parent.parent.name, registry.key_id(self.key))
        self.assertFalse((folder / "solve.py").stat().st_mode & stat.S_IWUSR)  # read-only bytes
        self.assertEqual(sorted(entry["parent"]), ["candidate.json"])
        again = registry.save_record(self.settings, self.key, b"print(1)\n", info={"origin": "A3"})
        self.assertEqual(again["info"], {"origin": "A2"})  # the first record stays; the new one is attached
        self.assertEqual(len(list((folder / "attachments").glob("*-record.json"))), 1)
        other_checker = dict(self.key, checker="0" * 64)
        self.assertNotEqual(registry.key_id(other_checker), registry.key_id(self.key))
        self.assertIsNone(registry.record(self.settings, other_checker, entry["sha256"]))

    def test_publication_is_atomic_against_the_token_the_comparison_saw(self):
        one = registry.save_record(self.settings, self.key, b"one\n", info={})["sha256"]
        two = registry.save_record(self.settings, self.key, b"two\n", info={})["sha256"]
        seen = registry.view(self.settings, self.key)["token"]
        registry.publish(self.settings, self.key, one, expected=seen, why="first")
        with self.assertRaises(registry.Conflict):  # the incumbent changed since `seen`
            registry.publish(self.settings, self.key, two, expected=seen, why="second")
        now = registry.view(self.settings, self.key)["token"]
        registry.add_eligible(self.settings, self.key, two, why="kept out")  # eligibility changed too
        with self.assertRaises(registry.Conflict):
            registry.publish(self.settings, self.key, two, expected=now, why="second")
        with self.assertRaises(registry.Refused):  # never published without a record
            registry.publish(self.settings, self.key, "f" * 64, expected=registry.view(self.settings, self.key)["token"],
                             why="x")

    def test_a_suspended_hash_never_returns_and_its_witness_joins_regression(self):
        one = complete(self.settings, self.problem, "one\n", self.root)
        two = registry.save_record(self.settings, self.key, b"two\n", info={})["sha256"]
        registry.add_eligible(self.settings, self.key, two, why="kept out")
        witness = self.problem.public[-1]
        view = registry.suspend(self.settings, self.key, one, why="confirmed failure", witnesses=[witness])
        self.assertIsNone(view["incumbent"])
        self.assertIn(one, view["suspended"])
        self.assertNotIn(one, view["eligible"])
        self.assertEqual(view["regression"], 1)
        token = view["token"]
        for action in (lambda: registry.publish(self.settings, self.key, one, expected=token, why="again"),
                       lambda: registry.add_eligible(self.settings, self.key, one, why="again"),
                       lambda: registry.rollback(self.settings, self.key, one, expected=token, why="back",
                                                 recheck={"ok": True, "sha256": one, "regression": 1})):
            with self.assertRaises(registry.Refused):
                action()
        self.assertEqual(registry.suspend(self.settings, self.key, one, why="again")["generation"],
                         view["generation"])  # idempotent
        self.assertEqual([h["action"] for h in registry.history(self.settings, self.key)].count("suspend"), 1)

    def test_a_rollback_needs_a_recheck_against_the_current_regression_suite(self):
        one = complete(self.settings, self.problem, "one\n", self.root)
        two = complete(self.settings, self.problem, "two\n", self.root)
        registry.suspend(self.settings, self.key, two, why="confirmed", witnesses=[self.problem.public[0]])
        token = registry.view(self.settings, self.key)["token"]
        rows = registry.regression_rows(self.settings, self.key)
        ran = {"regression_digest": registry.regression_evidence(self.settings, self.key)["digest"],
               "regression_cases": [r["name"] for r in rows], "inputs": [r["canonical"] for r in rows]}
        for recheck in ({}, {"ok": True, "sha256": one, "regression": 0} | ran,
                        {"ok": False, "sha256": one, "regression": 1} | ran, {"ok": True, "sha256": two, "regression": 1} | ran,
                        {"ok": True, "sha256": one, "regression": 1},  # count-only: names no case it ran
                        {"ok": True, "sha256": one, "regression": 1, "regression_cases": ran["regression_cases"]},
                        {"ok": True, "sha256": one, "regression": 1} | ran | {"regression_digest": "0" * 64},
                        {"ok": True, "sha256": one, "regression": 1} | ran | {"inputs": ["0" * 64]}):  # other inputs
            with self.assertRaises(registry.Refused):
                registry.rollback(self.settings, self.key, one, expected=token, why="back", recheck=recheck)
        view = registry.rollback(self.settings, self.key, one, expected=token, why="back",
                                 recheck={"ok": True, "sha256": one, "regression": 1} | ran)
        self.assertEqual(view["incumbent"], one)

    def test_release_rollback_rechecks_the_target_with_the_engine(self):
        from tests.support import algo_python
        from tests.test_select_units import GREEDY
        from fora import engine

        good, bad = engine.compose(GREEDY), engine.compose("def solve(instance, time_limit_s):\n    raise SystemExit(3)\n")
        p = self.problem
        release.publish(self.settings, p.slug, good, info={"why": "v1"}, problem=p)
        release.publish(self.settings, p.slug, bad, info={"why": "v2"}, problem=p)
        registry.suspend(self.settings, self.key, release.sha256(bad), why="post-release check failed")
        token = registry.view(self.settings, self.key)["token"]  # read before the recheck replay (issue 08)
        check = release.recheck(self.settings, p.slug, p, algo_python(), good, workers=2)
        self.assertTrue(check["ok"], check)
        entry = release.rollback(self.settings, p.slug, why="post-release check failed", problem=p, recheck=check,
                                 token=token)
        self.assertEqual(entry["version"], "v1")
        self.assertEqual(registry.view(self.settings, self.key)["incumbent"], release.sha256(good))
        self.assertEqual(release.current(self.settings, p.slug, problem=p)["version"], "v1")
        with self.assertRaises(release.NoTarget):  # the suspended v2 can never be rolled forward again
            release.rollback(self.settings, p.slug, why="forward", to="v2", problem=p,
                             recheck=release.recheck(self.settings, p.slug, p, algo_python(), bad),
                             token=registry.view(self.settings, self.key)["token"])

    def test_a_local_ledger_meets_an_empty_registry_on_first_touch(self):
        release.publish(self.settings, "toyknap", "print('local')\n", info={"why": "old run"})  # ledger only
        entry = release.current(self.settings, "toyknap", problem=self.problem)
        self.assertEqual(entry["version"], "v1")
        self.assertEqual(registry.view(self.settings, self.key)["incumbent"], release.sha256("print('local')\n"))


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-sub-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = two_problem_data(self.root)
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.sha = {s: complete(self.settings, p, f"# {s}\nprint(1)\n", self.root) for s, p in self.problems.items()}

    def build(self, slugs, name="pkg", **kw):
        return submission.build(self.settings, slugs, self.root / name, data_dir=self.data, log=lambda m: None, **kw)

    def test_stages_only_the_requested_problems_in_the_starter_layout(self):
        manifest = self.build(["toyknap2"])
        out = self.root / "pkg"
        self.assertEqual(sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()),
                         ["algorithms/toyknap2/solve.py", "frontieror.toml"])
        self.assertEqual(registry.sha256((out / "algorithms" / "toyknap2" / "solve.py").read_bytes()), self.sha["toyknap2"])
        path = submission.manifest_path(out)
        self.assertEqual(path.parent, out.parent)  # the manifest stays outside the archive
        row = manifest["problems"][0]
        self.assertEqual((row["problem"], row["sha256"], row["run"]), ("toyknap2", self.sha["toyknap2"], "toy/r1"))
        self.assertEqual(row["reviews"], ["C5-1.json"])
        self.assertEqual(row["gates"]["docker"], "pass")
        self.assertIn("not done", manifest["upload"])
        self.assertTrue(submission.verify(self.settings, out)["ok"])
        with self.assertRaises(submission.Refused):  # a package goes into a clean directory only
            self.build(["toyknap"])

    def test_a_changed_file_is_rejected(self):
        self.build(["toyknap", "toyknap2"])
        target = self.root / "pkg" / "algorithms" / "toyknap" / "solve.py"
        target.write_text(target.read_text() + "# edited by hand\n")
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertIn("algorithms/toyknap/solve.py: changed", result["problems"][0])
        # damaged registry bytes are refused at build time
        key = registry.key_of(self.problems["toyknap"], self.settings)
        stored = registry.record_dir(self.settings, key, self.sha["toyknap"]) / "solve.py"
        stored.chmod(0o644)
        stored.write_text("print('tampered')\n")
        with self.assertRaises(submission.Refused) as raised:
            self.build(["toyknap"], name="pkg2")
        self.assertIn("do not match their hash", str(raised.exception))
        self.assertFalse((self.root / "pkg2").exists())

    def test_a_stale_snapshot_is_rejected(self):
        snap = submission.take_snapshot(self.settings, ["toyknap", "toyknap2"], self.data)
        self.build(["toyknap", "toyknap2"], snapshot=snap)  # current: accepted
        newer = complete(self.settings, self.problems["toyknap"], "# newer\nprint(2)\n", self.root)
        with self.assertRaises(submission.Refused) as raised:
            self.build(["toyknap", "toyknap2"], name="pkg2", snapshot=snap)
        self.assertIn("stale snapshot: toyknap", str(raised.exception))
        self.assertFalse((self.root / "pkg2").exists())
        result = submission.verify(self.settings, self.root / "pkg")  # the earlier package is stale too
        self.assertFalse(result["ok"])
        self.assertIn(f"stale: the eligible incumbent is now {newer[:12]}", "; ".join(result["problems"]))

    def test_incomplete_evidence_is_packaged_and_flagged_never_refused(self):
        problem = self.problems["toyknap"]
        sha = complete(self.settings, problem, "# no docker\n", self.root, docker="unavailable")
        lines = []
        manifest = submission.build(self.settings, ["toyknap", "toyknap2"], self.root / "pkg", data_dir=self.data,
                                    log=lines.append)
        row = {r["problem"]: r for r in manifest["problems"]}["toyknap"]
        self.assertEqual((row["sha256"], row["status"]), (sha, "incumbent"))
        self.assertTrue(any("no passing Docker replay" in f for f in row["flags"]))
        self.assertTrue(any(line.startswith("!   toyknap: incumbent") for line in lines))
        self.assertEqual(manifest["fallback_entries"], [])

    def test_every_requested_problem_is_in_the_package_with_fallbacks_flagged(self):
        """Decision 3: a problem with no eligible incumbent is never left out. The registry's designation is used;
        without one the builder ranks the recorded hashes (suspended ones too) by the fallback criteria."""
        key1 = registry.key_of(self.problems["toyknap"], self.settings)
        key2 = registry.key_of(self.problems["toyknap2"], self.settings)
        registry.suspend(self.settings, key1, self.sha["toyknap"], why="confirmed infeasible answer on block-x")
        registry.suspend(self.settings, key2, self.sha["toyknap2"], why="confirmed infeasible answer on block-y")
        better = registry.sha256("# toyknap2 construction\n")
        registry.save_record(self.settings, key2, b"# toyknap2 construction\n", info={"origin": "A2 (construction)"},
                             evidence={"release.json": {"public": {"tiny_instance": 9.0}}})
        registry.set_fallback(self.settings, key2, better, tier="fallback", why="the best available solver",
                              unresolved=["no Docker replay of its public cases"])
        lines = []
        manifest = submission.build(self.settings, ["toyknap", "toyknap2"], self.root / "pkg", data_dir=self.data,
                                    log=lines.append)
        rows = {r["problem"]: r for r in manifest["problems"]}
        self.assertEqual(sorted(rows), ["toyknap", "toyknap2"])  # every requested problem has an entry
        self.assertEqual(rows["toyknap2"]["sha256"], better)  # the designation
        self.assertEqual(rows["toyknap2"]["status"], "fallback")
        self.assertEqual(rows["toyknap2"]["unresolved"], ["no Docker replay of its public cases"])
        self.assertEqual(rows["toyknap"]["sha256"], self.sha["toyknap"])  # no designation: chosen by the builder
        self.assertTrue(any("chosen by the builder" in f for f in rows["toyknap"]["flags"]))
        self.assertTrue(any("SUSPENDED" in f for f in rows["toyknap"]["flags"]))
        self.assertEqual(sorted(manifest["fallback_entries"]), ["toyknap", "toyknap2"])
        self.assertIn("FALLBACK ENTRIES", manifest["warning"])
        self.assertEqual(sum(line.startswith("!!! ") for line in lines), 2)  # loud on the console too
        out = self.root / "pkg"
        self.assertEqual(registry.sha256((out / "algorithms" / "toyknap2" / "solve.py").read_bytes()), better)
        self.assertTrue(submission.verify(self.settings, out)["ok"])
        # an eligible incumbent appearing later makes the fallback package stale
        complete(self.settings, self.problems["toyknap2"], "# repaired\nprint(3)\n", self.root)
        result = submission.verify(self.settings, out)
        self.assertFalse(result["ok"])
        self.assertIn("an eligible incumbent exists now", "; ".join(result["problems"]))

    def test_a_problem_that_never_produced_code_is_the_only_refusal(self):
        data = two_problem_data(self.root / "other")
        fresh = settings_at(self.root / "elsewhere")
        with self.assertRaises(submission.Refused) as raised:
            submission.build(fresh, ["toyknap"], self.root / "pkg3", data_dir=data, log=lambda m: None)
        self.assertIn("no solver bytes are recorded for it under any key", str(raised.exception))
        self.assertFalse((self.root / "pkg3").exists())


class SuspensionAcceptanceTest(unittest.TestCase):
    """P0-2: a baseline release, then a confirmed failure and an exhausted repair budget: the hash is absent
    from every eligible package, and a package staged before is invalidated."""

    def test_a_suspended_hash_is_absent_from_every_eligible_package(self):
        h = Harness(self, overrides={"run": {"docker": True}, "data": {"gate": 0}})
        h.docker_ready = True
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released")
        settings, problem = h.ctx.settings, h.problem
        key = registry.key_of(problem, settings)
        released = registry.view(settings, key)["incumbent"]
        self.assertEqual(released, release.sha256(h.released_source()))
        before = submission.build(settings, ["toyknap"], h.tmp / "pkg-before", data_dir=FIXTURES, log=lambda m: None)
        self.assertEqual(before["problems"][0]["sha256"], released)
        self.assertTrue(submission.verify(settings, h.tmp / "pkg-before")["ok"])
        # A6 finds a feasibility defeat with a planted witness; no repair ever fixes it (the budget is spent)
        build = h.a6_build

        def defeat(*args, **kw):
            out = build(*args, **kw)
            out["adversarial"]["train"] = [replace(c, expected={"feasible": True, "defeat": "empty", "why": "A6 case"})
                                           for c in out["adversarial"]["train"]]
            return out

        h.mock_a6_build.side_effect = defeat
        h.outcome = lambda tag, c: (INFEASIBLE, None) if c.name.endswith("adv-train-x") else (OK, 10.0)
        state = coordinator.improve_phase(problem, h.ctx)
        self.assertEqual(state["repairs"][0]["outcome"], "unresolved")
        view = registry.view(settings, key)
        self.assertIn(released, view["suspended"])
        self.assertNotIn(released, view["eligible"])
        self.assertIsNone(view["incumbent"])  # no eligible earlier version
        self.assertTrue(any("no eligible released solver" in u for u in state["unresolved"]))
        # decision 3: never unresolved: the best available solver is the flagged fallback, never an incumbent
        self.assertIn(state["status"], ("fallback", "last-resort"))
        designated = registry.fallback(settings, key)
        self.assertEqual(designated["sha256"], state["fallback"]["sha256"])
        self.assertTrue(designated["unresolved"])
        self.assertEqual(view["regression"], 1)  # the witness joined the registry's regression suite
        self.assertEqual(state["suspended"][0]["sha256"], released)
        # absent from every eligible entry: a new package carries the problem only as a flagged fallback entry
        after = submission.build(settings, ["toyknap"], h.tmp / "pkg-after", data_dir=FIXTURES, log=lambda m: None)
        self.assertEqual(after["problems"][0]["status"], designated["tier"])
        self.assertEqual(after["fallback_entries"], ["toyknap"])
        if after["problems"][0]["sha256"] == released:
            self.assertTrue(any("SUSPENDED" in f for f in after["problems"][0]["flags"]))
        result = submission.verify(settings, h.tmp / "pkg-before")
        self.assertFalse(result["ok"])
        self.assertTrue(any("suspended" in p for p in result["problems"]), result)
        self.assertTrue(submission.manifest_path(h.tmp / "pkg-before").with_name(
            "pkg-before.manifest.INVALIDATED.json").is_file())
        self.assertFalse(any(released in (row.get("entries") or {}).values() for row in registry.packages(settings)
                             if row.get("valid") and row.get("manifest") != str(submission.manifest_path((h.tmp / "pkg-after").resolve()))))
        # the run's incumbent stays its parent for further repair, but it can never be published again
        self.assertEqual(state["incumbent"]["id"], state["repairs"][0]["incumbent"])
        with self.assertRaises(registry.Refused):
            registry.publish(settings, key, released, expected=view["token"], why="again")


class MigrationTests(unittest.TestCase):
    def test_import_a_copy_of_a_worktree_ledger(self):
        root = Path(tempfile.mkdtemp(prefix="fora-mig-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        old = settings_at(root / "old-worktree")
        problem = toy_problem()
        release.publish(old, "toyknap", "print(1)\n", info={"candidate": "c1", "run": "toyknap/r1"})
        release.publish(old, "toyknap", "print(2)\n", info={"candidate": "c2"}, expected="v1")
        release.publish(old, "toyknap", "print(3)\n", info={"candidate": "c3"}, expected="v2")
        release.rollback(old, "toyknap", why="post-release check failed")  # v3 rolled back, v2 current
        release.keep_out(old, "toyknap", "print(4)\n", info={"candidate": "c4"})
        run = root / "old-worktree" / "runs" / "toyknap" / "r1"
        (run / "solutions" / "c1").mkdir(parents=True)
        (run / "solutions" / "c1" / "candidate.json").write_text(json.dumps({"solver": "print(1)"}))
        (run / "formulation.json").write_text("{}")
        (run / "release").mkdir()  # an older coordinator kept the C5 record of its release in the run folder
        (run / "release" / "release.json").write_text(json.dumps({"sha256": release.sha256("print(1)\n"),
                                                                  "review": "PASS", "docker": {"status": "pass"}}))
        source = root / "copy" / "releases"
        shutil.copytree(root / "old-worktree" / "state" / "releases", source)
        before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
        new = settings_at(root / "new-worktree")
        report = registry.import_ledger(new, source, problems={"toyknap": problem}, runs_dir=root / "old-worktree" / "runs",
                                        log=lambda m: None)
        outcome = {r["version"]: r["outcome"] for r in report["problems"]["toyknap"]["versions"]}
        self.assertEqual(outcome, {"v1": "eligible", "v2": "incumbent", "v3": "suspended", "v4": "eligible"})
        key = registry.key_of(problem, new)
        view = registry.view(new, key)
        self.assertEqual(view["incumbent"], release.sha256("print(2)\n"))
        self.assertIn(release.sha256("print(3)\n"), view["suspended"])
        record = registry.record(new, key, release.sha256("print(1)\n"))
        self.assertEqual(sorted(record["parent"]), ["candidate.json", "formulation.json"])
        self.assertEqual(record["info"]["ledger_version"], "v1")
        self.assertIn("release.json", record["evidence"])  # the run's C5 record of these exact bytes
        again = registry.import_ledger(new, source, problems={"toyknap": problem}, log=lambda m: None)
        self.assertEqual(registry.view(new, key)["generation"], view["generation"])  # idempotent
        self.assertEqual(again["problems"]["toyknap"]["incumbent"], view["incumbent"])
        self.assertEqual(before, {p: p.read_bytes() for p in source.rglob("*") if p.is_file()})  # read only


if __name__ == "__main__":
    unittest.main()
