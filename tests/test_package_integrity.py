"""Issues 22, 24 and 17 of the issue register: package verification covers every requested problem (22), a package is
never valid against a registry that moved under it (24), and every publication of the same bytes is its own record
(17). Offline: no model, no Docker (mocked or recorded evidence), no upload.

    starter/.venv/bin/python -B -m unittest tests.test_package_integrity -v
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import coordinator, registry, release, selection, submission
from fora.types import OK, Candidate, Case
from tests.support import FIXTURES
from tests.test_coord_flow import Harness, tagged
from tests.test_registry_submission import complete, settings_at

SLUGS = [f"pk{i}" for i in range(1, 9)]


def problem_data(root: Path, slugs: list[str]) -> Path:
    """A data folder with the toy fixture under each slug."""
    data = root / "data-pk"
    for slug in slugs:
        shutil.copytree(FIXTURES / "problems" / "toyknap", data / "problems" / slug)
        meta = json.loads((data / "problems" / slug / "problem.json").read_text())
        (data / "problems" / slug / "problem.json").write_text(json.dumps(meta | {"slug": slug}))
    return data


def regression_case(problem, root: Path, tag: str) -> Case:
    """A regression witness with content of its own (a distinct canonical input per tag)."""
    data = json.loads(Path(problem.public[-1].path).read_text())
    data["capacity"] += 1 + sum(map(ord, tag))
    path = root / "witnesses" / f"{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return Case(f"case-{tag}", str(path), 5, "regression")


# ------------------------------------------------------------------------------------------------- issue 22


class ManifestCoverageTests(unittest.TestCase):
    """Issue 22: one unique row and one algorithms/<slug>/solve.py per requested problem; every malformed or partial
    manifest fails verification, even with every staged file unchanged."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg22-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = problem_data(self.root, SLUGS)
        problems = {s: registry._problem(self.data, s) for s in SLUGS}
        for slug in SLUGS[:5]:  # five eligible incumbents
            complete(self.settings, problems[slug], f"# {slug}\nprint(1)\n", self.root)
        for slug in SLUGS[5:]:  # three designated fallbacks (nothing eligible)
            key = registry.key_of(problems[slug], self.settings)
            sha = registry.save_record(self.settings, key, f"# {slug} construction\n".encode(),
                                       info={"origin": "A2 (construction)"},
                                       evidence={"release.json": {"public": {"tiny_instance": 9.0}}})["sha256"]
            registry.set_fallback(self.settings, key, sha, tier="fallback", why="the best available solver",
                                  unresolved=["no Docker replay of its public cases"])
        self.out = self.root / "pkg"
        self.manifest = submission.build(self.settings, SLUGS, self.out, data_dir=self.data, log=lambda m: None)

    def test_an_intact_package_of_five_incumbents_and_three_flagged_fallbacks_passes(self):
        statuses = [r["status"] for r in self.manifest["problems"]]
        self.assertEqual((statuses.count("incumbent"), statuses.count("fallback")), (5, 3))
        self.assertEqual(sorted(self.manifest["fallback_entries"]), SLUGS[5:])
        self.assertEqual(submission.verify(self.settings, self.out), {"ok": True, "problems": []})

    def test_every_partial_or_malformed_manifest_fails_with_unchanged_files(self):
        path = submission.manifest_path(self.out)
        original = path.read_text()
        files = submission._files(self.out)
        first, fallback = SLUGS[0], SLUGS[5]

        def drop(m, slug):
            m["problems"] = [r for r in m["problems"] if r["problem"] != slug]

        def row(m, slug):
            return next(r for r in m["problems"] if r["problem"] == slug)

        variants = {
            "remove all rows": (lambda m: m.update(problems=[]), f"{first}: no manifest row"),
            "drop an incumbent row": (lambda m: drop(m, first), f"{first}: no manifest row"),
            "drop a fallback row": (lambda m: drop(m, fallback), f"{fallback}: no manifest row"),
            "duplicate a row": (lambda m: m["problems"].append(dict(row(m, first))), f"{first}: 2 manifest rows"),
            "substitute a slug": (lambda m: row(m, first).update(problem="pk9"), "pk9: a manifest row for a problem"),
            "swap two slugs": (lambda m: (row(m, SLUGS[1]).update(problem="tmp"), row(m, first).update(problem=SLUGS[1]),
                                          row(m, "tmp").update(problem=first)), "is not the registered solver"),
            "add an unlisted fallback": (lambda m: m["fallback_entries"].append("pk9"),
                                         "pk9: listed in fallback_entries"),
            "add a fallback row": (lambda m: (m["problems"].append(dict(row(m, fallback), problem="pk9")),
                                              m["fallback_entries"].append("pk9")), "pk9: a manifest row for a problem"),
            "leave a fallback out of the list": (lambda m: m["fallback_entries"].remove(fallback),
                                                 f"{fallback}: a fallback entry that is not flagged"),
            "relabel a fallback as incumbent": (lambda m: (row(m, fallback).update(status="incumbent"),
                                                           m["fallback_entries"].remove(fallback)),
                                                f"{fallback}: staged as incumbent"),
            "an unknown status": (lambda m: row(m, first).update(status="eligible"), "is not one of"),
            "a missing status": (lambda m: row(m, first).pop("status"), "is not one of"),
            "a short hash": (lambda m: row(m, first).update(sha256=row(m, first)["sha256"][:12]), "full SHA-256"),
            "rows not a list": (lambda m: m.update(problems={"x": 1}), "malformed manifest"),
            "a row not an object": (lambda m: m["problems"].__setitem__(0, first), "malformed manifest"),
            "a row without a slug": (lambda m: m["problems"][0].pop("problem"), "malformed manifest"),
            "files not a mapping": (lambda m: m.update(files=[]), "malformed manifest"),
            "fallback list not a list": (lambda m: m.update(fallback_entries=first), "malformed manifest"),
            "snapshot problems removed": (lambda m: m["snapshot"].update(problems={}), "not in the package's snapshot"),
            "snapshot missing": (lambda m: m.pop("snapshot"), "malformed manifest"),
        }
        for name, (change, expected) in variants.items():
            with self.subTest(name):
                tampered = json.loads(original)
                change(tampered)
                path.write_text(json.dumps(tampered))
                result = submission.verify(self.settings, self.out)  # never raises
                self.assertFalse(result["ok"], name)
                self.assertTrue(any(expected in p for p in result["problems"]), (name, result["problems"]))
                self.assertEqual(submission._files(self.out), files)  # the staged files never changed
        path.write_text(original)
        self.assertEqual(submission.verify(self.settings, self.out), {"ok": True, "problems": []})

    def test_a_missing_or_extra_solver_file_fails(self):
        target = self.out / "algorithms" / SLUGS[0] / "solve.py"
        data = target.read_bytes()
        target.unlink()
        problems = submission.verify(self.settings, self.out)["problems"]
        self.assertTrue(any(f"{SLUGS[0]}: no staged algorithms/{SLUGS[0]}/solve.py" in p for p in problems), problems)
        target.write_bytes(data)
        extra = self.out / "algorithms" / "pk9" / "solve.py"
        extra.parent.mkdir(parents=True)
        extra.write_text("print(9)\n")
        problems = submission.verify(self.settings, self.out)["problems"]
        self.assertTrue(any("pk9: a staged solver for a problem" in p for p in problems), problems)
        shutil.rmtree(extra.parent)
        self.assertTrue(submission.verify(self.settings, self.out)["ok"])


# ------------------------------------------------------------------------------------------------- issue 24


class SnapshotFreshnessTests(unittest.TestCase):
    """Issue 24: a regression registered while a package is staged, registered or waiting for verification leaves no
    valid stale copy, even when every solver hash stayed the same; a rechecked, rebuilt package passes."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg24-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = problem_data(self.root, ["toyknap", "toyknap2"])
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.keys = {s: registry.key_of(p, self.settings) for s, p in self.problems.items()}
        self.sha = {s: complete(self.settings, p, f"# {s}\nprint(1)\n", self.root) for s, p in self.problems.items()}

    def build(self, name="pkg", **kw):
        return submission.build(self.settings, ["toyknap", "toyknap2"], self.root / name, data_dir=self.data,
                                log=lambda m: None, **kw)

    def regression(self, slug: str, tag: str) -> dict:
        return registry.add_regressions(self.settings, self.keys[slug],
                                        [regression_case(self.problems[slug], self.root, tag)], why=f"test {tag}")

    def copy(self, name: str) -> Path:
        """A copy of the package and its manifest elsewhere (the same files, the same manifest)."""
        target = self.root / name
        shutil.copytree(self.root / "pkg", target)
        shutil.copyfile(submission.manifest_path(self.root / "pkg"), submission.manifest_path(target))
        return target

    def assert_rebuilt_package_passes(self):
        snap = submission.take_snapshot(self.settings, ["toyknap", "toyknap2"], self.data)
        manifest = self.build("pkg-rebuilt", snapshot=snap)
        self.assertEqual({r["sha256"] for r in manifest["problems"]}, set(self.sha.values()))  # the same solvers
        self.assertEqual(submission.verify(self.settings, self.root / "pkg-rebuilt"), {"ok": True, "problems": []})

    def test_a_regression_registered_just_before_registration_refuses_the_build(self):
        register = registry.register_package

        def late(*args, **kw):
            self.regression("toyknap", "before-registration")
            return register(*args, **kw)

        with mock.patch.object(registry, "register_package", side_effect=late):
            with self.assertRaises(submission.Refused) as raised:
                self.build()
        self.assertIn("toyknap", str(raised.exception))
        self.assertFalse((self.root / "pkg").exists())
        self.assertFalse(submission.manifest_path(self.root / "pkg").exists())
        self.assert_rebuilt_package_passes()

    def test_a_regression_registered_just_after_registration_refuses_the_build(self):
        register = registry.register_package

        def early(*args, **kw):
            out = register(*args, **kw)
            self.regression("toyknap", "after-registration")
            return out

        with mock.patch.object(registry, "register_package", side_effect=early):
            with self.assertRaises(submission.Refused) as raised:
                self.build()
        self.assertIn("rebuild", str(raised.exception))
        self.assertFalse((self.root / "pkg").exists())
        self.assertFalse(submission.manifest_path(self.root / "pkg").exists())
        self.assertFalse(any(r.get("valid") and r.get("status") != "ready" for r in registry.packages(self.settings)))
        self.assert_rebuilt_package_passes()

    def test_a_regression_registered_before_verification_rejects_every_stale_copy(self):
        self.build()
        self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])
        copy = self.copy("pkg-copy")
        self.assertTrue(submission.verify(self.settings, copy)["ok"])  # the same registered package
        self.regression("toyknap", "before-verification")
        for package in (self.root / "pkg", copy):
            result = submission.verify(self.settings, package)
            self.assertFalse(result["ok"], package)
            self.assertTrue(any("toyknap" in p for p in result["problems"]), result)
        self.assertEqual(registry.view(self.settings, self.keys["toyknap"])["incumbent"], self.sha["toyknap"])
        self.assert_rebuilt_package_passes()

    def test_a_lost_invalidation_still_leaves_no_valid_stale_copy(self):
        """A writer that dies between its registry change and the package invalidation (or never invalidates): the
        recheck at verification compares generation and required regression evidence with the snapshot."""
        self.build()
        copy = self.copy("pkg-copy")
        with mock.patch.object(registry, "invalidate_problem_packages", return_value=[]):
            self.regression("toyknap", "lost-invalidation")
        for package in (self.root / "pkg", copy):
            result = submission.verify(self.settings, package)
            self.assertFalse(result["ok"], package)
            self.assertTrue(any("toyknap: stale" in p for p in result["problems"]), result)
        # verification invalidated the stale package in the registry (rebuild from a fresh snapshot)
        self.assertFalse(any(r.get("valid") for r in registry.packages(self.settings)))
        self.assert_rebuilt_package_passes()

    def test_changed_required_regression_evidence_is_stale_without_a_generation_change(self):
        self.regression("toyknap", "kept")
        self.build()
        self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])
        row = registry.regression_rows(self.settings, self.keys["toyknap"])[0]
        stored = Path(row["path"])
        data = json.loads(stored.read_text())
        data["capacity"] += 7  # the required input itself changed; no registry transition, no generation change
        stored.write_text(json.dumps(data))
        generation = registry.view(self.settings, self.keys["toyknap"])["generation"]
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(any("required regression evidence changed" in p for p in result["problems"]), result)
        self.assertEqual(registry.view(self.settings, self.keys["toyknap"])["generation"], generation)

    def test_eligible_releases_link_evidence_covering_the_current_required_cases(self):
        added = self.regression("toyknap", "after-release")["added"]
        manifest = self.build()
        rows = {r["problem"]: r for r in manifest["problems"]}
        coverage = rows["toyknap"]["coverage"]
        self.assertEqual((coverage["required"], coverage["missing"]), (1, added))
        self.assertTrue(any("does not cover" in f for f in rows["toyknap"]["flags"]))
        self.assertEqual(rows["toyknap2"]["coverage"], {"required": 0, "missing": [], "covered_by": [],
                                                        "digest": rows["toyknap2"]["coverage"]["digest"]})
        # a passing recheck of these exact bytes against the current suite covers the new case
        key = self.keys["toyknap"]
        registry.attach(self.settings, key, self.sha["toyknap"], "rollback-recheck",
                        {"ok": True, "sha256": self.sha["toyknap"], "regression": 1, "regression_cases": added})
        manifest = self.build("pkg-2")
        row = {r["problem"]: r for r in manifest["problems"]}["toyknap"]
        self.assertEqual(row["coverage"]["missing"], [])
        self.assertTrue(row["coverage"]["covered_by"])
        self.assertFalse(any("does not cover" in f for f in row["flags"]))


class RegressionEvidenceStateTests(unittest.TestCase):
    """Issue 24 bound to issue 07: a package is built and verified only on required regression evidence that is
    VERIFIED against its seal or genuinely EMPTY. A removed, truncated or corrupt index, or a seal lost under an intact
    index, refuses the build and fails verification of a package built before, with every solver hash unchanged; the
    package's regression digest is the seal's."""

    DAMAGE = {  # what is done to the sealed store of toyknap -> its issue-07 state
        "index removed": (lambda index, seal: index.unlink(), "missing"),
        "index truncated": (lambda index, seal: index.write_bytes(index.read_bytes()[:len(index.read_bytes()) // 2]),
                            "corrupt"),
        "index emptied": (lambda index, seal: index.write_text("[]"), "inconsistent"),
        "index corrupt": (lambda index, seal: index.write_text('{"not": "a list of rows"}'), "corrupt"),
        "seal removed": (lambda index, seal: seal.unlink(), "needs-backfill"),
        "seal corrupt": (lambda index, seal: seal.write_text("{"), "corrupt"),
    }

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg07-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = problem_data(self.root, ["toyknap", "toyknap2"])
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.keys = {s: registry.key_of(p, self.settings) for s, p in self.problems.items()}
        self.sha = {s: complete(self.settings, p, f"# {s}\nprint(1)\n", self.root) for s, p in self.problems.items()}
        registry.add_regressions(self.settings, self.keys["toyknap"],
                                 [regression_case(self.problems["toyknap"], self.root, "sealed")], why="test")
        folder = registry.home(self.settings, self.keys["toyknap"])
        self.index, self.seal = folder / "regression" / "cases.json", folder / registry.REGRESSION_SEAL

    def build(self, name="pkg", slugs=("toyknap", "toyknap2"), **kw):
        return submission.build(self.settings, list(slugs), self.root / name, data_dir=self.data, log=lambda m: None,
                                **kw)

    def state(self, slug="toyknap") -> str:
        return registry.regression_evidence(self.settings, self.keys[slug])["state"]

    def incumbents(self) -> dict:
        return {s: registry.view(self.settings, k)["incumbent"] for s, k in self.keys.items()}

    def test_an_intact_package_verifies_and_carries_the_seals_digest(self):
        self.assertEqual((self.state(), self.state("toyknap2")), ("verified", "empty"))
        manifest = self.build()
        self.assertEqual(submission.verify(self.settings, self.root / "pkg"), {"ok": True, "problems": []})
        snap = manifest["snapshot"]["problems"]
        self.assertEqual(snap["toyknap"]["regression_digest"], json.loads(self.seal.read_text())["digest"])
        self.assertEqual([snap[s]["regression_state"] for s in ("toyknap", "toyknap2")], ["ok", "empty"])
        self.assertEqual({r["problem"]: r["coverage"]["required"] for r in manifest["problems"]},
                         {"toyknap": 1, "toyknap2": 0})

    def test_damaged_evidence_fails_verification_of_a_built_package_with_unchanged_solvers(self):
        for what, (damage, state) in self.DAMAGE.items():
            with self.subTest(damage=what):
                self.setUp()
                self.build()
                self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])
                damage(self.index, self.seal)
                self.assertEqual(self.state(), state)
                result = submission.verify(self.settings, self.root / "pkg")
                self.assertFalse(result["ok"])
                self.assertTrue(any(f"toyknap: stale: the required regression evidence changed since the snapshot "
                                    f"and is held ({state})" in p for p in result["problems"]), result)
                self.assertEqual(self.incumbents(), self.sha)  # the same solvers: only the evidence changed

    def test_a_build_on_damaged_evidence_is_refused_and_a_truly_empty_store_still_verifies(self):
        for what, (damage, state) in self.DAMAGE.items():
            with self.subTest(damage=what):
                self.setUp()
                damage(self.index, self.seal)
                with self.assertRaises(submission.Refused) as raised:
                    self.build()
                self.assertIn(f"toyknap: the required regression evidence is held ({state})", str(raised.exception))
                self.assertFalse((self.root / "pkg").exists())
                self.build("pkg-empty", slugs=["toyknap2"])  # no seal, no index, nothing ever added
                self.assertEqual(submission.verify(self.settings, self.root / "pkg-empty"),
                                 {"ok": True, "problems": []})

    def test_a_snapshot_or_package_from_before_the_seal_binding_is_refused(self):
        snap = submission.take_snapshot(self.settings, ["toyknap", "toyknap2"], self.data)
        for row in snap["problems"].values():
            row.pop("regression_state")
        with self.assertRaises(submission.Refused) as raised:
            self.build(snapshot=snap)
        self.assertIn("predates", str(raised.exception))
        # a package the earlier build registered (its snapshot rows carry no regression state)
        self.build()
        path = submission.manifest_path(self.root / "pkg")
        manifest = json.loads(path.read_text())
        for row in manifest["snapshot"]["problems"].values():
            row.pop("regression_state")
        text = json.dumps(manifest, indent=2)
        path.write_text(text)
        rows = registry.packages(self.settings)
        next(r for r in rows if r["id"] == manifest["package_id"])["manifest_sha256"] = registry.sha256(text)
        (registry.location(self.settings) / registry.PACKAGES).write_text(json.dumps(rows))
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(any("predates" in p for p in result["problems"]), result)


class DesignationBindingTests(unittest.TestCase):
    """Task 6 (bullet 4): a fallback designation is bound by a digest over its whole content (tier, evidence,
    unresolved cases, quality warnings) to the snapshot, the package registration and verification. Redesignating the
    SAME hash with a different warning makes every staged copy stale (invalidated, and rejected even when the
    invalidation is lost), refuses a build from an earlier snapshot or during registration; a rebuild passes."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg-designation-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = problem_data(self.root, ["toyknap", "toyknap2"])
        self.problems = {s: registry._problem(self.data, s) for s in ("toyknap", "toyknap2")}
        self.keys = {s: registry.key_of(p, self.settings) for s, p in self.problems.items()}
        complete(self.settings, self.problems["toyknap"], "# toyknap\nprint(1)\n", self.root)
        key = self.keys["toyknap2"]
        self.fallback = registry.save_record(self.settings, key, b"# toyknap2 construction\n",
                                             info={"origin": "A2 (construction)"},
                                             evidence={"release.json": {"public": {"tiny_instance": 9.0}}})["sha256"]
        self.designate("the best available solver", ["no Docker replay of its public cases"])

    def designate(self, why: str, unresolved: list[str]) -> dict:
        return registry.set_fallback(self.settings, self.keys["toyknap2"], self.fallback, tier="fallback", why=why,
                                     unresolved=unresolved, rank={"public_native": True, "blocking_count": 0})

    def warn(self) -> dict:
        """The same hash designated again with a quality warning (paired finalize 5b) and another unresolved case."""
        return self.designate(f"the best available solver; QUALITY REGRESSION ({selection.QUALITY_REGRESSION}): worse "
                              "on ordinary validation than the suspended incumbent",
                              ["no Docker replay of its public cases", "1 required case unmeasured"])

    def build(self, name="pkg", **kw) -> dict:
        return submission.build(self.settings, ["toyknap", "toyknap2"], self.root / name, data_dir=self.data,
                                log=lambda m: None, **kw)

    def copy(self, name: str) -> Path:
        target = self.root / name
        shutil.copytree(self.root / "pkg", target)
        shutil.copyfile(submission.manifest_path(self.root / "pkg"), submission.manifest_path(target))
        return target

    def test_the_designation_digest_is_bound_to_snapshot_registration_and_row(self):
        manifest = self.build()
        row = {r["problem"]: r for r in manifest["problems"]}["toyknap2"]
        designated = registry.fallback(self.settings, self.keys["toyknap2"])
        self.assertEqual(row["fallback"]["digest"], designated["digest"])
        self.assertEqual(row["fallback"]["digest"], registry.designation_digest(row["designation"]))
        self.assertEqual(row["designation"]["unresolved"], ["no Docker replay of its public cases"])
        self.assertEqual(manifest["snapshot"]["problems"]["toyknap2"]["fallback_digest"], designated["digest"])
        registered = next(r for r in registry.packages(self.settings) if r["id"] == manifest["package_id"])
        self.assertEqual(registered["designations"], {"toyknap2": designated["digest"]})
        auth = row["authorization"]  # bullet 5: the designation's own authorization, of the current serial
        self.assertEqual((auth["kind"], auth["designation"]["serial"], auth["designation"]["digest"]),
                         ("designation", designated["serial"], designated["digest"]))
        self.assertEqual(auth["packaging"], manifest["packaging"])
        self.assertEqual(submission.verify(self.settings, self.root / "pkg"), {"ok": True, "problems": []})

    def test_redesignating_the_same_hash_with_another_warning_makes_every_copy_stale(self):
        self.build()
        copy = self.copy("pkg-copy")
        self.assertTrue(submission.verify(self.settings, copy)["ok"])
        self.warn()
        self.assertEqual(registry.view(self.settings, self.keys["toyknap2"])["fallback"], self.fallback)  # same hash
        self.assertFalse(any(r.get("valid") for r in registry.packages(self.settings)))  # invalidated at once
        for package in (self.root / "pkg", copy):
            result = submission.verify(self.settings, package)
            self.assertFalse(result["ok"], package)
            self.assertTrue(any("toyknap2: stale: the fallback designation" in p for p in result["problems"]), result)
        manifest = self.build("pkg-rebuilt")  # rebuilt from a fresh snapshot: the new warning is in the row
        row = {r["problem"]: r for r in manifest["problems"]}["toyknap2"]
        self.assertEqual(row["sha256"], self.fallback)
        self.assertTrue(row["quality_regression"])
        self.assertIn("1 required case unmeasured", row["unresolved"])
        self.assertEqual(manifest["quality_regressions"], ["toyknap2"])
        designations = [a for a in registry.authorizations(self.settings, self.keys["toyknap2"], self.fallback)
                        if a["kind"] == "designation"]
        self.assertEqual(len(designations), 2)  # one authorization per designation, the earlier one kept
        self.assertEqual(row["authorization"]["id"], designations[-1]["id"])
        self.assertEqual(submission.verify(self.settings, self.root / "pkg-rebuilt"), {"ok": True, "problems": []})

    def test_a_lost_invalidation_still_fails_verification(self):
        self.build()
        with mock.patch.object(registry, "invalidate_problem_packages", return_value=[]):
            self.warn()
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(any("changed since the package was built" in p for p in result["problems"]), result)
        self.assertTrue(any("changed since the snapshot" in p for p in result["problems"]), result)

    def test_a_snapshot_taken_before_a_redesignation_is_refused(self):
        snap = submission.take_snapshot(self.settings, ["toyknap", "toyknap2"], self.data)
        self.warn()
        with self.assertRaises(submission.Refused) as raised:
            self.build(snapshot=snap)
        self.assertIn("toyknap2: the fallback designation", str(raised.exception))
        self.assertFalse((self.root / "pkg").exists())

    def test_a_redesignation_while_the_package_is_registered_refuses_the_build(self):
        register = registry.register_package
        for lost in (False, True):
            with self.subTest(invalidation_lost=lost):
                def early(*args, **kw):
                    out = register(*args, **kw)
                    if lost:
                        with mock.patch.object(registry, "invalidate_problem_packages", return_value=[]):
                            self.warn()
                    else:
                        self.warn()
                    return out

                with mock.patch.object(registry, "register_package", side_effect=early):
                    with self.assertRaises(submission.Refused):
                        self.build("pkg-lost" if lost else "pkg")
                self.assertFalse(any(r.get("valid") for r in registry.packages(self.settings)))
        self.assertFalse((self.root / "pkg").exists())

    def test_a_snapshot_or_manifest_from_before_the_binding_is_refused(self):
        snap = submission.take_snapshot(self.settings, ["toyknap", "toyknap2"], self.data)
        for row in snap["problems"].values():
            row.pop("fallback_digest")
        with self.assertRaises(submission.Refused) as raised:
            self.build(snapshot=snap)
        self.assertIn("toyknap2: the snapshot predates the binding of fallback designations", str(raised.exception))
        self.assertNotIn("toyknap:", str(raised.exception))  # an incumbent-only problem is unaffected
        self.build()
        path = submission.manifest_path(self.root / "pkg")
        manifest = json.loads(path.read_text())
        row = next(r for r in manifest["problems"] if r["problem"] == "toyknap2")
        row["fallback"].pop("digest")
        manifest["snapshot"]["problems"]["toyknap2"].pop("fallback_digest")
        text = json.dumps(manifest, indent=2)
        path.write_text(text)
        rows = registry.packages(self.settings)
        next(r for r in rows if r["id"] == manifest["package_id"])["manifest_sha256"] = registry.sha256(text)
        (registry.location(self.settings) / registry.PACKAGES).write_text(json.dumps(rows))
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(any("predates the binding of fallback designations" in p for p in result["problems"]), result)


class AlwaysASolverTests(unittest.TestCase):
    """Task 6 (bullet 6): the always-a-solver chain in a package: an eligible release, a successfully rechecked
    eligible rollback, a designated (suspended) fallback, an explicit last-resort designation and a builder-chosen entry
    are counted apart; a suspended fallback is never described as eligible; genuine coverage gaps on an intact suite
    are disclosed, never refused; a problem with no solver bytes is reported and no package of it verifies. (The
    bounded construction and the last-resort tier of the chain itself: tests.test_coord_flow, 771-810.)"""

    SLUGS = ["pa", "pb", "pc", "pd", "pe"]

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg-chain-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.data = problem_data(self.root, self.SLUGS + ["pz"])
        self.problems = {s: registry._problem(self.data, s) for s in self.SLUGS + ["pz"]}
        self.keys = {s: registry.key_of(p, self.settings) for s, p in self.problems.items()}
        self.sha = {"pa": complete(self.settings, self.problems["pa"], "# pa\nprint(1)\n", self.root)}
        # pb: its incumbent was suspended; an earlier eligible release came back through a rechecked rollback
        earlier = complete(self.settings, self.problems["pb"], "# pb earlier\nprint(1)\n", self.root)
        later = complete(self.settings, self.problems["pb"], "# pb later\nprint(2)\n", self.root)
        registry.suspend(self.settings, self.keys["pb"], later, why="confirmed failure on block-1")
        registry.rollback(self.settings, self.keys["pb"], earlier, expected=registry.view(self.settings, self.keys["pb"])
                          ["token"], recheck={"ok": True, "sha256": earlier, "regression": 0, "regression_cases": [],
                                              "inputs": []}, why="rechecked rollback")
        self.sha["pb"] = earlier
        # pc: a suspended solver designated as the fallback, on an intact suite that its evidence does not cover
        suspended = complete(self.settings, self.problems["pc"], "# pc\nprint(1)\n", self.root)
        registry.suspend(self.settings, self.keys["pc"], suspended, why="confirmed failure on block-2")
        registry.add_regressions(self.settings, self.keys["pc"], [regression_case(self.problems["pc"], self.root, "gap")],
                                 why="a restored case nobody ran")
        registry.set_fallback(self.settings, self.keys["pc"], suspended, tier="fallback", why="the best available",
                              unresolved=["suspended: confirmed failure on block-2"])
        self.sha["pc"] = suspended
        # pd: nothing passes the public cases: an explicit last-resort designation
        self.sha["pd"] = registry.save_record(self.settings, self.keys["pd"], b"# pd attempt\n",
                                              info={"origin": "A2 (construction)"})["sha256"]
        registry.set_fallback(self.settings, self.keys["pd"], self.sha["pd"], tier="last-resort",
                              why="no candidate passes every public case", unresolved=["fails tiny_instance"])
        # pe: a recorded, suspended solver and no designation: chosen by the builder
        self.sha["pe"] = complete(self.settings, self.problems["pe"], "# pe\nprint(1)\n", self.root)
        registry.suspend(self.settings, self.keys["pe"], self.sha["pe"], why="confirmed failure on block-3")

    def build(self, slugs=None, name="pkg", lines=None) -> dict:
        return submission.build(self.settings, list(slugs or self.SLUGS), self.root / name, data_dir=self.data,
                                log=(lines.append if lines is not None else (lambda m: None)))

    def test_every_tier_is_counted_apart_and_a_suspended_fallback_is_never_eligible(self):
        lines = []
        manifest = self.build(lines=lines)
        rows = {r["problem"]: r for r in manifest["problems"]}
        self.assertEqual({s: rows[s]["sha256"] for s in self.SLUGS}, self.sha)
        self.assertEqual({s: rows[s]["status"] for s in ("pa", "pb", "pc", "pd")},
                         {"pa": "incumbent", "pb": "incumbent", "pc": "fallback", "pd": "last-resort"})
        self.assertEqual((rows["pb"]["authorization"]["kind"], rows["pa"]["authorization"]["kind"]),
                         ("rollback", "publication"))
        counts = manifest["counts"]
        self.assertEqual((counts["incumbent"], counts["last-resort"], counts["chosen_by_builder"], counts["other"]),
                         (2, 1, 1, 0))
        self.assertEqual(counts["fallback"] + counts["last-resort"], 3)
        self.assertTrue(any(line.startswith("entries: 2 eligible incumbent(s)") for line in lines), lines)
        for slug in ("pc", "pe"):  # suspended: flagged so, never presented as eligible
            self.assertNotEqual(rows[slug]["status"], "incumbent")
            self.assertTrue(any(f.startswith("SUSPENDED (not eligible)") for f in rows[slug]["flags"]), rows[slug])
            self.assertIn(slug, manifest["fallback_entries"])
        self.assertTrue(any("does not cover 1 of 1 current required regression case" in f for f in rows["pc"]["flags"]))
        self.assertTrue(rows["pd"]["flags"][0].startswith("LAST-RESORT"))
        self.assertEqual(submission.verify(self.settings, self.root / "pkg"), {"ok": True, "problems": []})
        path = submission.manifest_path(self.root / "pkg")
        manifest["counts"]["last-resort"] = 0  # counts that disagree with the rows fail (the manifest is re-registered)
        text = json.dumps(manifest, indent=2, default=str)
        path.write_text(text)
        rows_ = registry.packages(self.settings)
        next(r for r in rows_ if r["id"] == manifest["package_id"])["manifest_sha256"] = registry.sha256(text)
        (registry.location(self.settings) / registry.PACKAGES).write_text(json.dumps(rows_))
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(any("entry counts" in p for p in result["problems"]), result)

    def test_a_better_record_without_a_designation_invalidates_the_builders_choice(self):
        key = self.keys["pz"]
        registry.save_record(self.settings, key, b"# failed\n", info={"origin": "A2"})
        before = registry.view(self.settings, key)["generation"]
        self.assertEqual(self.build(["pz"])["problems"][0]["status"], "last-resort")
        self.assertTrue(submission.verify(self.settings, self.root / "pkg")["ok"])
        better = registry.save_record(self.settings, key, b"# passed\n", info={"origin": "A2"},
                                      evidence={"release.json": {"public": {"tiny_instance": 10.0},
                                                                 "docker": {"status": "pass"}}})
        self.assertEqual(before, registry.view(self.settings, key)["generation"])
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertIn("builder's fallback choice", str(result["problems"]))
        self.assertEqual(self.build(["pz"], "fresh")["problems"][0]["sha256"], better["sha256"])

    def test_a_problem_without_solver_bytes_is_reported_and_no_package_of_it_verifies(self):
        with self.assertRaises(submission.Refused) as raised:
            self.build(self.SLUGS + ["pz"])
        self.assertIn("pz: no solver bytes are recorded for it under any key", str(raised.exception))
        self.assertFalse((self.root / "pkg").exists())
        result = submission.verify(self.settings, self.root / "pkg")
        self.assertFalse(result["ok"])
        self.assertTrue(result["problems"][0].startswith("no manifest"), result)

    def test_damaged_required_evidence_is_refused_while_a_genuine_gap_is_only_disclosed(self):
        self.build(["pc"])  # an intact suite: the uncovered case is disclosed (above), the build is not refused
        index = registry.home(self.settings, self.keys["pc"]) / "regression" / "cases.json"
        index.write_text("[]")  # damaged: refused, whatever the solver
        with self.assertRaises(submission.Refused) as raised:
            self.build(["pc"], name="pkg-2")
        self.assertIn("pc: the required regression evidence is held", str(raised.exception))


# ------------------------------------------------------------------------------------------------- issue 17


class PublicationRecordTests(unittest.TestCase):
    """Issue 17: identical bytes keep their original record; every publication is a separate record with its full
    evidence, and the manifest names the publication that authorized the bytes next to their original generation."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-pkg17-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = registry._problem(FIXTURES, "toyknap")
        self.key = registry.key_of(self.problem, self.settings)

    def release_info(self, sha: str, protocol: str, run: str, *, review: str = "PASS", docker: str = "pass"):
        c5 = {"sha256": sha, "review": review, "passed": review == "PASS", "gate": [] if review == "PASS" else ["x"],
              "docker": {"status": docker}, "approval": {"decision": review},
              "required_regressions": {"digest": f"required-{protocol}", "count": 0, "cases": []}}
        approval = self.root / run / "reviews" / "C5A-1.json"
        approval.parent.mkdir(parents=True, exist_ok=True)
        approval.write_text(json.dumps({"checkpoint": "C5A", "decision": review, "subject": "c-old"}))
        approval.with_name("C5A-1.binding.json").write_text(json.dumps({
            "checkpoint": "C5A", "decision": review, "artifact_sha256": sha, "author_models_used": ["opus-x"],
            "reviewer_models_used": ["gpt-y"], "independent": True, "same_family": False}))
        info = {"candidate": "c-old", "origin": "archive", "run": run, "why": f"won under {protocol}",
                "provenance": {"generating_commit": None, "generating_run": "old/run", "run_mode": "paired",
                               "protocol_digest": protocol, "protocol_source": "frozen at launch (protocol.json)",
                               "release_commit": "c" * 40, "release_run": run, "historical": True,
                               "qualification": {"qualified": review == "PASS", "source": f"paired decision {protocol}"},
                               "reviews": []}}
        return info, {"release.json": c5, "docker.json": {"status": docker}}, [approval]

    def publish(self, text: str, sha: str, protocol: str, run: str, *, token=None, **kw):
        info, evidence, reviews = self.release_info(sha, protocol, run, **kw)
        return release.publish(self.settings, "toyknap", text, info=info, evidence=evidence, reviews=reviews,
                               problem=self.problem,
                               token=token if token is not None else registry.view(self.settings, self.key)["token"])

    def test_a_republished_archive_shows_its_original_generation_and_latest_successful_release(self):
        old = "# archived solver\nprint(1)\n"
        authorship = registry._authorship(["claude-opus-4"], ["submission 2: its author call records"])
        sha = registry.import_candidate(self.settings, self.key, old.encode(), provenance={
            "source": "submission 2 archive", "label": "submission 2", "run": "old/run", "candidate": "c-old",
            "authorship": authorship})["sha256"]
        original = registry.record(self.settings, self.key, sha)
        registry.qualify(self.settings, self.key, sha, why="rechecked",
                         recheck={"ok": True, "sha256": sha, "regression": 0, "regression_cases": []})
        self.publish(old, sha, "protocol-1", "toyknap/r-p1")  # its first publication under the old protocol
        complete(self.settings, self.problem, "# newer\nprint(2)\n", self.root)  # replaced by other bytes
        self.publish(old, sha, "protocol-2", "toyknap/r-p2")  # requalified and republished under a new protocol
        latest = registry.publication(self.settings, self.key, sha)
        with self.assertRaises(release.Conflict):  # a later failed attempt on the same bytes (a stale comparison)
            self.publish(old, sha, "protocol-3", "toyknap/r-p3", token="0:-", review="REVISE", docker="fail")
        self.assertEqual(registry.view(self.settings, self.key)["incumbent"], sha)
        # the original record and bytes are untouched
        self.assertEqual(registry.record(self.settings, self.key, sha), original)
        # every publication is its own uniquely identified record with its full evidence, as is the failed attempt
        records = registry.publications(self.settings, self.key, sha)
        published = [p for p in records if p["status"] == "published"]
        self.assertEqual([p["info"]["provenance"]["protocol_digest"] for p in published], ["protocol-1", "protocol-2"])
        self.assertEqual(len({p["id"] for p in records}), len(records))
        self.assertEqual(latest["id"], published[-1]["id"])
        attempts = [p for p in records if p["status"] != "published"]
        self.assertTrue(any(p["info"]["provenance"]["protocol_digest"] == "protocol-3" for p in attempts))
        for entry in records:
            folder = registry.record_dir(self.settings, self.key, sha) / registry.PUBLICATIONS / entry["id"]
            self.assertIn("release.json", entry["evidence"])
            self.assertEqual(json.loads((folder / "evidence" / "release.json").read_text())["sha256"], sha)
        # the package: the publication that authorized these bytes, beside their original generation
        out = self.root / "pkg"
        manifest = submission.build(self.settings, ["toyknap"], out, data_dir=FIXTURES, log=lambda m: None)
        row = manifest["problems"][0]
        self.assertEqual((row["sha256"], row["status"]), (sha, "incumbent"))
        self.assertEqual(row["publication"]["id"], latest["id"])
        self.assertEqual((row["provenance"]["protocol_digest"], row["provenance"]["release_run"]),
                         ("protocol-2", "toyknap/r-p2"))
        self.assertEqual(row["provenance"]["publication"], latest["id"])
        self.assertEqual((row["gates"]["c5_review"], row["gates"]["docker"], row["gates"]["docker_evidence"],
                          row["gates"]["required_regressions"]), ("PASS", "pass", "pass", "required-protocol-2"))
        self.assertTrue(any(r["checkpoint"] == "C5A" and r["decision"] == "PASS" for r in row["provenance"]["reviews"]))
        self.assertEqual((row["generation"]["run"], row["generation"]["source"], row["generation"]["authorship"]),
                         ("old/run", "submission 2 archive", authorship))
        self.assertEqual(row["provenance"]["generating_run"], "old/run")
        self.assertEqual(submission.verify(self.settings, out), {"ok": True, "problems": []})

    def test_every_successful_publication_reapproval_and_recheck_appends_its_own_authorization(self):
        """Task 6 (bullet 5): the generation record stays immutable; a publication, a same-byte reapproval and a
        rechecked rollback each append a distinct authorization (generating phase and revision, authors, parent,
        comparison, protocol, native and Docker evidence, C5A); a later failed attempt appends nothing; the manifest
        points to the latest successful applicable one, with its packaging revision."""
        old = "# archived solver\nprint(1)\n"
        authorship = registry._authorship(["claude-opus-4"], ["submission 2: its author call records"])
        sha = registry.import_candidate(self.settings, self.key, old.encode(), provenance={
            "source": "submission 2 archive", "label": "submission 2", "run": "old/run", "candidate": "c-old",
            "authorship": authorship})["sha256"]
        original = registry.record(self.settings, self.key, sha)
        registry.qualify(self.settings, self.key, sha, why="rechecked",
                         recheck={"ok": True, "sha256": sha, "regression": 0, "regression_cases": []})
        self.publish(old, sha, "protocol-1", "toyknap/r-p1")
        newer = complete(self.settings, self.problem, "# newer\nprint(2)\n", self.root)
        self.publish(old, sha, "protocol-2", "toyknap/r-p2")  # a same-byte reapproval under a new protocol
        with self.assertRaises(release.Conflict):  # a later failed attempt (a stale comparison)
            self.publish(old, sha, "protocol-3", "toyknap/r-p3", token="0:-", review="REVISE", docker="fail")
        found = registry.authorizations(self.settings, self.key, sha)
        self.assertEqual([(a["kind"], a.get("protocol")) for a in found],
                         [("qualification", None), ("publication", "protocol-1"), ("publication", "protocol-2")])
        self.assertEqual(len({a["id"] for a in found}), 3)
        latest = registry.authorization(self.settings, self.key, sha)
        self.assertEqual((latest["kind"], latest["protocol"], latest["c5a"], latest["docker"], latest["candidate"]),
                         ("publication", "protocol-2", "PASS", "pass", "c-old"))
        self.assertEqual(latest["publication"], registry.publication(self.settings, self.key, sha)["id"])
        self.assertEqual((latest["authors"]["models"], latest["generating"]["run"]), (["claude-opus-4"], "old/run"))
        self.assertTrue(latest["evidence"]["release.json"] and latest["evidence"]["docker.json"])
        # a rechecked rollback is an authorization of its own, relying on the latest publication's evidence
        registry.publish(self.settings, self.key, newer, expected=registry.view(self.settings, self.key)["token"],
                         why="the newer version again")
        check = {"ok": True, "sha256": sha, "regression": 0, "regression_cases": [], "inputs": []}
        registry.rollback(self.settings, self.key, sha, expected=registry.view(self.settings, self.key)["token"],
                          recheck=check, why="back to the archived solver")
        rolled = registry.authorization(self.settings, self.key, sha)
        self.assertEqual((rolled["kind"], rolled["publication"], rolled["protocol"], rolled["recheck"]["ok"]),
                         ("rollback", latest["publication"], "protocol-2", True))
        # later failed attempts append nothing: a stale token, a count-only recheck
        token = registry.view(self.settings, self.key)["token"]
        registry.publish(self.settings, self.key, newer, expected=token, why="newer once more")
        for attempt in (lambda: registry.rollback(self.settings, self.key, sha, expected=token, recheck=check, why="x"),
                        lambda: registry.rollback(self.settings, self.key, sha, why="x", recheck={
                            "ok": True, "sha256": sha, "regression": 0},
                            expected=registry.view(self.settings, self.key)["token"])):
            with self.assertRaises((registry.Conflict, registry.Refused)):
                attempt()
        self.assertEqual(registry.authorization(self.settings, self.key, sha)["id"], rolled["id"])
        registry.rollback(self.settings, self.key, sha, expected=registry.view(self.settings, self.key)["token"],
                          recheck=check, why="back again")
        again = registry.authorization(self.settings, self.key, sha)
        self.assertNotEqual(again["id"], rolled["id"])
        self.assertEqual(registry.record(self.settings, self.key, sha), original)  # the generation record never changed
        out = self.root / "pkg"
        manifest = submission.build(self.settings, ["toyknap"], out, data_dir=FIXTURES, log=lambda m: None)
        row = manifest["problems"][0]
        self.assertEqual((row["authorization"]["id"], row["authorization"]["kind"]), (again["id"], "rollback"))
        self.assertEqual(row["authorization"]["packaging"], manifest["packaging"])
        self.assertEqual((row["authorization"]["protocol"], row["publication"]["id"]), ("protocol-2", latest["publication"]))
        self.assertEqual(submission.verify(self.settings, out), {"ok": True, "problems": []})

    def test_a_solver_generated_after_a_revision_change_keeps_its_own_phase_revision(self):
        h = Harness(self)
        settings = h.ctx.settings
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "a" * 40, "dirty": False}):
            state = coordinator.baseline_phase(h.problem, h.ctx)
        key = registry.key_of(h.problem, settings)
        base = registry.view(settings, key)["incumbent"]
        h.evolved = [Candidate(solver=tagged("H1"), origin="A3", method="m1", parent=state["incumbent"]["id"])]
        h.outcome = lambda tag, case: (OK, 12.0) if tag.startswith("H1") else (OK, 10.0)
        with mock.patch.object(coordinator, "code_revision", return_value={"commit": "b" * 40, "dirty": False}):
            state = coordinator.improve_phase(h.problem, h.ctx)
        self.assertEqual(state["incumbent"]["origin"], "A3")
        sha = registry.view(settings, key)["incumbent"]
        self.assertNotEqual(sha, base)
        prov = registry.record(settings, key, sha)["info"]["provenance"]
        self.assertEqual((prov["generating_commit"], prov["generating_phase"]), ("b" * 40, "improve"))
        first = registry.record(settings, key, base)["info"]["provenance"]
        self.assertEqual((first["generating_commit"], first["generating_phase"]), ("a" * 40, "baseline"))
        manifest = submission.build(settings, ["toyknap"], h.tmp / "pkg", data_dir=FIXTURES, log=lambda m: None)
        row = manifest["problems"][0]
        self.assertEqual((row["sha256"], row["provenance"]["generating_commit"], row["provenance"]["generating_phase"]),
                         (sha, "b" * 40, "improve"))
        self.assertTrue(submission.verify(settings, h.tmp / "pkg")["ok"])


if __name__ == "__main__":
    unittest.main()
