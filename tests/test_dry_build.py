"""Plan task 15 step 5, the dry build: stage the eight problems from a DISPOSABLE COPY of the live registry with
fora.submission's snapshot, build and verify, count the eligible, fallback and last-resort entries apart, and show that
a missing, duplicate, substituted or stale row fails verification with its reason. Every case works on its own fresh
copy; the live registry, the problem data and the saved submissions are only read. Skipped when the live registry or
the problem data are not on this machine.

    starter/.venv/bin/python -B -m unittest tests.test_dry_build -v

A registry copy is not isolated by itself: packages.json names each registered package's manifest by its absolute
path, and every invalidation (a redesignation, a suspension, a stale verify) writes an INVALIDATED marker beside that
manifest. `disposable_copy` points those paths into the temporary folder first, as README "Rollout" tells a person
running the same dry build by hand.
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, registry, submission
from tests.support import ROOT, registry_as_of

LIVE_REGISTRY = ROOT.parent / "registry"
LIVE_PACKAGE = ROOT.parent / "AgenticOR-five" / "submissions" / "20261222-paired"
DATA = ROOT / "data"
SLUGS = ("barnhart2000", "bodur2017", "cordeau2006", "fischetti1998", "hoffman1993", "nagy2015", "stocksim2026",
         "wang2019_lmts")
# The entries the live registry packaged on 22 December and still packages in the dry build of 23 December (plan task 6
# review: 4 incumbents and 4 flagged fallbacks); asserted only while the live registry still holds exactly them.
DECEMBER_22 = {"barnhart2000": ("incumbent", "a8ea8dccce62"), "bodur2017": ("incumbent", "b75beb1bae24"),
               "cordeau2006": ("fallback", "f73c83f44ad5"), "fischetti1998": ("incumbent", "4f899f54df39"),
               "hoffman1993": ("fallback", "7264e2b0911e"), "nagy2015": ("incumbent", "801eaa363951"),
               "stocksim2026": ("fallback", "ba44c6eddaac"), "wang2019_lmts": ("fallback", "b4987960c8bd")}


def live_available() -> bool:
    return (DATA / "image" / "image.json").is_file() and all(
        (LIVE_REGISTRY / slug).is_dir() and (DATA / "problems" / slug / "problem.json").is_file() for slug in SLUGS)


def _writable(root: Path) -> None:
    for path in root.rglob("*"):  # records are read-only once written; the copy must be writable and removable
        if not path.is_symlink():
            path.chmod(path.stat().st_mode | 0o200)


def disposable_copy(test: unittest.TestCase) -> Path:
    """A fresh temporary folder holding `registry/`, a full copy of the live registry, whose registered packages'
    manifests are redirected into `foreign/` beside it (so an invalidation on the copy never writes beside a live
    manifest). Removed after the test."""
    tmp = Path(tempfile.mkdtemp(prefix="fora-drybuild-"))
    test.addCleanup(lambda: (_writable(tmp), shutil.rmtree(tmp, ignore_errors=True)))
    copy = tmp / "registry"
    shutil.copytree(LIVE_REGISTRY, copy, symlinks=True, ignore=shutil.ignore_patterns(".DS_Store"))
    _writable(copy)
    (tmp / "foreign").mkdir()
    packages = copy / registry.PACKAGES
    if packages.is_file():
        rows = json.loads(packages.read_text())
        for row in rows:
            row["manifest"] = str(tmp / "foreign" / Path(row["manifest"]).name)
        packages.write_text(json.dumps(rows, indent=2))
    return tmp


def live_state() -> dict:
    """What a dry build must never change: the live registry's package list and the markers beside live manifests."""
    packages = LIVE_REGISTRY / registry.PACKAGES
    rows = json.loads(packages.read_text()) if packages.is_file() else []
    markers = {}
    for row in rows:
        marker = Path(row["manifest"]).with_name(Path(row["manifest"]).stem + ".INVALIDATED.json")
        markers[str(marker)] = marker.read_bytes() if marker.is_file() else None
    return {"packages": packages.read_bytes() if packages.is_file() else None, "markers": markers}


@unittest.skipUnless(live_available(), "the live registry or the problem data is not beside this worktree")
class DryBuild(unittest.TestCase):
    """The eight problems staged from a disposable copy: one row and one solver per problem, tiers counted apart, every
    non-incumbent entry flagged; then one tampered copy per case, each failing verify with its reason."""

    def setUp(self):
        before = live_state()
        self.addCleanup(lambda: self.assertEqual(live_state(), before, "the live registry was written"))

    def build(self) -> tuple[Path, object, Path, dict]:
        """(temporary folder, settings, package folder, manifest) of a clean build on a fresh copy; FORA_REGISTRY points
        at the copy for the rest of the test only."""
        tmp = disposable_copy(self)
        env = mock.patch.dict(os.environ, {registry.ENV_VAR: str(tmp / "registry")})
        env.start()
        self.addCleanup(env.stop)
        settings = config.load()
        self.assertEqual(registry.location(settings), tmp / "registry")  # the resolved path is the copy
        snap = submission.take_snapshot(settings, list(SLUGS), DATA)
        (tmp / "snap.json").write_text(json.dumps(snap))
        out = tmp / "pkg"
        lines = []
        manifest = submission.build(settings, list(SLUGS), out, data_dir=DATA, snapshot=snap, log=lines.append)
        self.assertTrue(any(line.startswith("entries: ") for line in lines), lines)
        self.assertEqual(submission.verify(settings, out), {"ok": True, "problems": []})
        return tmp, settings, out, manifest

    def rewrite(self, out: Path, change) -> None:
        path = submission.manifest_path(out)
        manifest = json.loads(path.read_text())
        change(manifest)
        path.write_text(json.dumps(manifest, indent=2))

    def failed(self, settings, out: Path) -> list[str]:
        result = submission.verify(settings, out)
        self.assertFalse(result["ok"])
        return result["problems"]

    def test_the_eight_problems_stage_with_tiers_counted_apart_and_every_fallback_flagged(self):
        tmp, settings, out, manifest = self.build()
        rows = {r["problem"]: r for r in manifest["problems"]}
        self.assertEqual(sorted(rows), sorted(SLUGS))
        self.assertEqual(len(manifest["problems"]), len(SLUGS))  # exactly one row per problem
        counts = manifest["counts"]
        self.assertEqual(counts, submission.tiers(manifest["problems"]))
        self.assertEqual(counts["incumbent"] + counts["fallback"] + counts["last-resort"], len(SLUGS))
        self.assertEqual(counts["other"], 0)
        for slug in SLUGS:
            row = rows[slug]
            self.assertEqual(manifest["files"][f"algorithms/{slug}/solve.py"], row["sha256"])
            view = registry.view(settings, registry.key_of(registry._problem(DATA, slug), settings))
            if view["incumbent"]:  # the eligible incumbent, never flagged as a fallback
                self.assertEqual((row["status"], row["sha256"]), ("incumbent", view["incumbent"]), slug)
                self.assertNotIn(slug, manifest["fallback_entries"])
                continue
            designated = registry.fallback(settings, registry.key_of(registry._problem(DATA, slug), settings))
            if designated:  # the registry's designation, bound by its digest, flagged with its tier
                self.assertEqual((row["status"], row["sha256"]), (designated["tier"], designated["sha256"]), slug)
                self.assertEqual(row["fallback"]["digest"], designated["digest"])
            self.assertIn(slug, manifest["fallback_entries"])
            self.assertTrue(any(row["status"].upper() in f for f in row["flags"]), slug)
        self.assertEqual(sorted(manifest["fallback_entries"]),
                         sorted(s for s, r in rows.items() if r["status"] != "incumbent"))
        if manifest["fallback_entries"]:
            self.assertIn("FALLBACK ENTRIES", manifest["warning"])
        self.assertIn("not done", manifest["upload"])
        found = {s: (r["status"], r["sha256"][:12]) for s, r in rows.items()}
        if found == DECEMBER_22:  # the live registry as reviewed: 4 incumbents and 4 flagged fallbacks
            self.assertEqual((counts["incumbent"], counts["fallback"], counts["last-resort"], counts["chosen_by_builder"]),
                             (4, 4, 0, 0))

    def test_a_missing_row_fails_verify(self):
        _tmp, settings, out, _manifest = self.build()
        self.rewrite(out, lambda m: m.update(problems=[r for r in m["problems"] if r["problem"] != "nagy2015"]))
        problems = self.failed(settings, out)
        self.assertIn("nagy2015: no manifest row for a requested problem", problems)
        self.assertIn("the manifest differs from the one registered with the package", problems)

    def test_a_duplicate_row_fails_verify(self):
        _tmp, settings, out, _manifest = self.build()
        self.rewrite(out, lambda m: m["problems"].append(
            dict(next(r for r in m["problems"] if r["problem"] == "barnhart2000"))))
        problems = self.failed(settings, out)
        self.assertIn("barnhart2000: 2 manifest rows (exactly one per problem)", problems)

    def test_a_substituted_row_fails_verify_even_when_the_package_is_self_consistent(self):
        _tmp, settings, out, manifest = self.build()
        slug, sha, other, key = None, None, None, None
        for row in manifest["problems"]:  # another recorded solver of the same problem
            key = registry.key_of(registry._problem(DATA, row["problem"]), settings)
            others = [h for h in registry.records(settings, key) if h != row["sha256"]]
            if others:
                slug, sha, other = row["problem"], row["sha256"], others[0]
                break
        if slug is None:
            self.skipTest("no problem of the live registry has a second recorded solver")
        target = out / "algorithms" / slug / "solve.py"
        target.chmod(0o644)
        target.write_bytes(registry.solver_bytes(settings, key, other))  # the staged bytes, their files entry and the
        self.rewrite(out, lambda m: (m["files"].update({f"algorithms/{slug}/solve.py": other}),  # row all agree
                                     next(r for r in m["problems"] if r["problem"] == slug).update(sha256=other)))
        problems = self.failed(settings, out)
        self.assertIn(f"{slug}: {other[:12]} is not the registered solver of the package ({sha[:12]})", problems)

    def test_a_stale_row_fails_verify_after_the_same_fallback_is_redesignated_with_another_warning(self):
        tmp, settings, out, manifest = self.build()
        row = next((r for r in manifest["problems"] if (r.get("fallback") or {}).get("serial") is not None), None)
        if row is None:
            self.skipTest("no designated fallback in the live registry")
        slug = row["problem"]
        key = registry.key_of(registry._problem(DATA, slug), settings)
        view, now = registry.view(settings, key), registry.fallback(settings, key)
        redone = registry.set_fallback(settings, key, now["sha256"], tier=now["tier"],
                                       why=now["why"] + " [dry build: another warning]",
                                       unresolved=now.get("unresolved"), rank=now.get("rank"), actor="dry build",
                                       expected=view["token"], serial=view["fallback_serial"])
        self.assertEqual(redone["sha256"], row["sha256"])  # the same bytes ...
        self.assertNotEqual(redone["digest"], row["fallback"]["digest"])  # ... another designation
        problems = self.failed(settings, out)
        self.assertTrue(any(p.startswith("invalidated in the registry:") for p in problems), problems)
        self.assertIn(f"{slug}: stale: the fallback designation of {row['sha256'][:12]} changed since the package was "
                      "built (the same hash; its tier, evidence, unresolved cases or warnings): rebuild", problems)
        # the registered live package of the copy was invalidated too: its marker landed in the temporary folder
        foreign = [p.name for p in (tmp / "foreign").iterdir()]
        self.assertTrue(all(name.endswith(".INVALIDATED.json") for name in foreign))

    def test_a_stale_row_fails_verify_after_an_incumbent_is_suspended(self):
        _tmp, settings, out, manifest = self.build()
        row = next((r for r in manifest["problems"] if r["status"] == "incumbent"), None)
        if row is None:
            self.skipTest("no eligible incumbent in the live registry")
        slug, sha = row["problem"], row["sha256"]
        registry.suspend(settings, registry.key_of(registry._problem(DATA, slug), settings), sha,
                         why="dry build: a confirmed failure after packaging", actor="dry build")
        problems = self.failed(settings, out)
        self.assertTrue(any(p.startswith("invalidated in the registry:") for p in problems), problems)
        self.assertTrue(any(p.startswith(f"{slug}: {sha[:12]} is suspended") for p in problems), problems)
        self.assertTrue(any(p.startswith(f"{slug}: stale: the incumbent moved") for p in problems), problems)

    def test_a_file_the_manifest_does_not_name_fails_verify(self):
        _tmp, settings, out, _manifest = self.build()
        (out / "submit.log").write_text("left by the submission tool")
        self.assertIn("unexpected files in the package: ['submit.log']", self.failed(settings, out))

    @unittest.skipUnless(submission.manifest_path(LIVE_PACKAGE).is_file(), "the package of 22 December is not here")
    def test_the_package_of_22_december_must_be_rebuilt_not_verified(self):
        """The saved package predates task 6's binding of designations: on a COPY of it and of the registry as it was
        before the later designations (its registration pointed at the copied manifest), verify fails and invalidates
        that registration. Run on the live package, it would invalidate the live registration; rebuild from a fresh
        snapshot instead."""
        tmp = disposable_copy(self)
        registry_as_of(tmp / "registry")
        package = tmp / LIVE_PACKAGE.name
        shutil.copytree(LIVE_PACKAGE, package, symlinks=True)
        shutil.copyfile(submission.manifest_path(LIVE_PACKAGE), submission.manifest_path(package))
        old = json.loads(submission.manifest_path(package).read_text())
        rows = json.loads((tmp / "registry" / registry.PACKAGES).read_text())
        for row in rows:
            if row.get("id") == old.get("package_id"):
                row["manifest"] = str(submission.manifest_path(package))
        (tmp / "registry" / registry.PACKAGES).write_text(json.dumps(rows, indent=2))
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(tmp / "registry")}):
            settings = config.load()
            problems = self.failed(settings, package)
            fallbacks = [s for s in old.get("fallback_entries") or []]
            for slug in fallbacks:
                self.assertIn(f"{slug}: the manifest predates the binding of fallback designations (no designation "
                              "digest): rebuild from a fresh snapshot", problems)
            invalidated = [r for r in registry.packages(settings) if r.get("id") == old.get("package_id")]
            if fallbacks and invalidated:
                self.assertIs(invalidated[0]["valid"], False)  # what verify would do to the live registration
        self.assertTrue(submission.manifest_path(package).with_name(
            submission.manifest_path(package).stem + ".INVALIDATED.json").is_file() or not fallbacks)


if __name__ == "__main__":
    unittest.main()
