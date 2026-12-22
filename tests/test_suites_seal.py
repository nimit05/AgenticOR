"""Review P1 of 22 December 2026: overfitting protection that fails closed.

1. The shared exposure history is SEALED (fora.suites.Exposure): a deleted, emptied, rolled-back or hand-edited
   exposure.json is exposure UNKNOWN (suites.Unreadable), never "nothing was ever exposed", so a training input can
   never enter a validation suite through a lost history. A brand-new problem still starts empty, records written
   before the seal migrate on first use, an interrupted write is accepted, concurrent writers keep the seal, and an
   explicit reset or a rebuild from run artefacts (the history import) restores service.
2. Final suites (C5) get the generator-lineage and exposure checks validation suites get: a final case made by a
   generator (version or normalized fingerprint) that made training cases is a related training variant and is
   dropped, a final suite is not certified while exposure is unknown, and C5 holds when too few cases survive.
3. Plan task 3: the scale ladder's cases, including those of the generator A6 revises for a missing tier (written
   with its own generator.py under cases/scale/), are A6 training data: neither they, renamed copies, nor any case of
   that generator or a cosmetic variant can enter a scored or final suite; a disclosed regression and its copies stay
   out too. A5 covers the relevant scales with its own generators instead (its default suites reach size level 1).

Offline, temporary folders only (the registry is a temporary folder too).

    starter/.venv/bin/python -B -m unittest tests.test_suites_seal -v
"""

import json
import os
import shutil
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from fora import coordinator, registry, suites
from fora.agents import a5_checker as a5
from fora.types import ADV_VALIDATION, REGRESSION, STRESS, TRAIN, VALIDATION, Case, digest
from tests.test_coord_flow import Harness
from tests.test_registry_evidence import knap
from tests.test_registry_submission import settings_at
from tests.test_suites_history import GEN_A, GEN_A_COSMETIC, GEN_OTHER, Fixture, put, row

FP = suites.generator_fingerprint


class SealFixture(Fixture):
    """The Fixture of tests.test_suites_history (a temporary registry, worktrees wt-new and wt-b) plus worktree A,
    which registers training cases."""

    def setUp(self):
        super().setUp()
        self.a = settings_at(self.root / "wt-a")
        self.a.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        self.store_a = suites.Store.of(self.a, "toyknap", self.problem)
        self.trained = 0

    def training(self, data: dict | None = None, *, generator: str | None = None) -> dict:
        """Worktree A registers one training case (with its generator.py beside it when `generator` is given)."""
        self.trained += 1
        data = data or knap(60 + self.trained, [2, 3, self.trained], [4, 4, 1])
        folder = Path(self.a.root) / "runs" / "toyknap" / "ra" / "cases" / f"train{self.trained}"
        if generator:
            put(folder / "generator.py", text=generator)
        path = put(folder / f"train-k{self.trained}.json", data)
        self.store_a.register([Case(f"train-k{self.trained}", str(path), 5, TRAIN)], run="toyknap/ra")
        self.assertIn("train", suites._lookup(self.shared(), suites.hashes(path))[1]["roles"])
        return data

    def copy_of(self, data: dict, name: str) -> Case:
        """The training input renamed and key-reordered as a validation case with a verified witness."""
        return self.scored(name, text=json.dumps(data, sort_keys=True, indent=3))

    def freeze_copy(self, data: dict, label: str) -> dict:
        return self.store_b.freeze(VALIDATION, [self.copy_of(data, f"val-{label}"), *self.fresh(label)],
                                   run="toyknap/rb", minimum=3, generator=self.generator("other", GEN_OTHER))

    def assert_held(self, data: dict, label: str, why: str) -> str:
        """The training input cannot enter a validation suite: nothing is certified unseen (exposure unknown)."""
        with self.assertRaises(suites.EmptySuite) as raised:
            self.freeze_copy(data, label)
        text = str(raised.exception)
        self.assertIn("exposure unknown", text)
        self.assertIn(why, text)
        return text

    def seal(self, where: str = "beside") -> dict:
        path = self.exposure.seal_path if where == "beside" else self.exposure.mirror_path
        return json.loads(path.read_text())

    def stressed(self, prefix: str, count: int = 2) -> list[Case]:
        """Final (sealed STRESS) cases with verified witnesses."""
        return [replace(c, kind=STRESS) for c in self.fresh(prefix, count)]


class FailClosedTests(SealFixture):
    """Reproductions of the review: before the seal each of these read as an empty history and let the training
    input into scored validation."""

    def test_a_deleted_history_is_unknown_never_empty(self):
        seen = self.training()
        early = self.store_b.freeze(VALIDATION, self.fresh("early"), run="toyknap/rb", minimum=3,
                                    generator=self.generator("other", GEN_OTHER))
        self.exposure.path.unlink()
        with self.assertRaises(suites.Unreadable) as raised:
            self.exposure._read()
        self.assertIn("missing", str(raised.exception))
        self.assert_held(seen, "deleted", "missing")
        # nothing is written in its place: not by a training write, not by a store
        more = put(Path(self.b.root) / "runs" / "toyknap" / "rb" / "cases" / "train" / "train-b0.json", knap(91, [3], [3]))
        self.assertEqual(self.store_b.register([Case("train-b0", str(more), 5, TRAIN)], run="toyknap/rb"), 1)
        self.assertFalse(self.exposure.path.exists())
        # suites frozen before are held back and dropped by the label check
        self.assertIsNone(self.store_b.available(VALIDATION, run="toyknap/rb"))
        self.assertEqual(self.store_b.suite(early["suite"]["id"])["status"], "frozen")
        kept, dropped = suites.honest(early["cases"], self.store_b)
        self.assertEqual(kept, [])
        self.assertTrue(all("exposure unknown" in why for why in dropped.values()), dropped)

    def test_an_emptied_history_is_unknown_never_empty(self):
        seen = self.training()
        for label, text in (("braces", "{}"), ("skeleton", json.dumps(self.exposure._empty(), indent=1)),
                            ("nothing", "")):
            with self.subTest(label):
                self.exposure.path.write_text(text)
                self.assertRaises(suites.Unreadable, self.exposure._read)
                self.assert_held(seen, label, "" if label == "nothing" else "behind their seal")

    def test_a_rolled_back_history_is_unknown(self):
        self.training()
        older = self.exposure.path.read_bytes()
        later = self.training()
        self.exposure.path.write_bytes(older)  # an older copy of the file (a backup, a checkout)
        with self.assertRaises(suites.Unreadable) as raised:
            self.exposure._read()
        self.assertIn("behind their seal", str(raised.exception))
        self.assert_held(later, "rollback", "behind their seal")
        # a copy is held beside the records; the file itself stays as it was found
        self.assertEqual(self.exposure.path.read_bytes(), older)
        self.assertEqual([p.read_bytes() for p in self.exposure.folder.glob("exposure.json.held-*")], [older])

    def test_rolling_back_the_records_and_their_beside_seal_is_seen_by_the_mirror(self):
        self.training()
        folder_copy = self.root / "backup"
        shutil.copytree(self.exposure.folder, folder_copy)
        later = self.training()
        shutil.rmtree(self.exposure.folder)
        shutil.copytree(folder_copy, self.exposure.folder)  # the whole specification folder restored from a backup
        self.assert_held(later, "folder-rollback", "behind their seal")

    def test_deleting_the_specification_folder_or_every_exposure_folder_is_seen_by_the_mirror(self):
        seen = self.training()
        self.assertTrue(self.exposure.mirror_path.is_file())
        self.assertEqual(self.exposure.mirror_path.parent, registry.location(self.a) / "toyknap")
        shutil.rmtree(self.exposure.folder)
        self.assert_held(seen, "folder", "missing")
        shutil.rmtree(self.exposure.folder.parent)  # <registry>/<slug>/exposure/
        self.assert_held(seen, "exposure", "missing")

    def test_a_hand_edit_is_unknown(self):
        seen = self.training()
        data = json.loads(self.exposure.path.read_text())
        data["cases"] = {}  # every input forgotten, the serial kept
        data["loose"] = {}
        self.exposure.path.write_text(json.dumps(data, indent=1))
        self.assert_held(seen, "edited", "differ from their seal")

    def test_a_lost_or_corrupt_seal_is_unknown(self):
        seen = self.training()
        beside, mirror = self.exposure.seal_path, self.exposure.mirror_path
        intact = beside.read_bytes()
        beside.unlink()  # one copy lost: the other still vouches for the records, the next write restores it
        self.assertIn("cases", self.exposure._read())
        self.training()
        self.assertEqual(json.loads(beside.read_text())["sha256"], json.loads(mirror.read_text())["sha256"])
        beside.unlink()
        mirror.unlink()  # both copies lost: sealed records without their seal
        self.assert_held(seen, "no-seal", "seal is missing")
        beside.write_bytes(intact[: len(intact) // 2])
        self.assert_held(seen, "torn-seal", "seal")


class LifecycleTests(SealFixture):
    def test_a_brand_new_problem_starts_empty_and_is_sealed_from_its_first_write(self):
        self.assertFalse(self.exposure.folder.exists())
        self.assertEqual(self.exposure._read()["cases"], {})
        frozen = self.store_b.freeze(VALIDATION, self.fresh("first"), run="toyknap/rb", minimum=3,
                                     generator=self.generator("other", GEN_OTHER))
        self.assertEqual(len(frozen["cases"]), 3)
        records = json.loads(self.exposure.path.read_text())
        beside, mirror = self.seal("beside"), self.seal("mirror")
        self.assertEqual(beside, mirror)
        self.assertEqual(beside["serial"], records["serial"])
        self.assertEqual(beside["sha256"], suites.hashlib.sha256(self.exposure.path.read_bytes()).hexdigest())
        self.assertIsNone(beside["pending"])
        self.assertEqual(beside["counts"]["cases"], 3)
        serial = beside["serial"]
        self.training()
        self.assertGreater(self.seal()["serial"], serial)  # every write moves the serial on

    def write_pre_seal(self, data: dict) -> dict:
        """Records as the code before the seal wrote them: no serial, no seal file."""
        old = self.exposure._empty()
        suites._note_case(old, suites.hashes(put(self.root / "old" / "t.json", data)), role_="train", name="old-t",
                          run="toyknap/r0", track=None, worktree="/old/wt", shared=True, generator="g0")
        old["history"] = {"wt|f|old-t": {"name": "old-t", "role": "train"}}
        self.exposure.folder.mkdir(parents=True, exist_ok=True)
        self.exposure.path.write_text(json.dumps(old, indent=1, default=str))
        return old

    def test_records_written_before_the_seal_migrate_on_first_read(self):
        seen = knap(77, [1, 4], [6, 2])
        old = self.write_pre_seal(seen)
        self.assertEqual(self.exposure._read()["cases"], old["cases"])  # readable as they are
        snapshot = self.exposure.snapshot()  # first use under the lock: sealed in place
        self.assertEqual({k: v for k, v in snapshot.items() if k != "serial"}, old)
        records = json.loads(self.exposure.path.read_text())
        self.assertEqual(records["serial"], 1)
        self.assertEqual({k: v for k, v in records.items() if k != "serial"}, old)  # nothing else changed
        self.assertEqual(self.seal()["how"], "migration")
        self.assertEqual(self.seal("mirror")["sha256"], self.seal()["sha256"])
        self.assertIn("seen before", self.freeze_copy(seen, "migrated")["dropped"]["val-migrated"])
        self.exposure.path.unlink()  # from now on a lost file is noticed
        self.assert_held(seen, "lost-after-migration", "missing")

    def test_records_written_before_the_seal_migrate_on_first_write(self):
        seen = knap(78, [2, 4], [6, 1])
        old = self.write_pre_seal(seen)
        self.training()
        records = json.loads(self.exposure.path.read_text())
        self.assertEqual(records["serial"], 1)
        self.assertEqual(self.seal()["how"], "migration")
        self.assertTrue(set(old["cases"]) < set(records["cases"]))
        self.exposure.path.write_text(json.dumps(old, indent=1))  # the pre-seal copy put back: behind their seal
        self.assert_held(seen, "pre-seal-back", "behind their seal")

    def test_a_missing_file_with_quarantined_copies_is_not_a_new_problem(self):
        self.exposure.folder.mkdir(parents=True)
        (self.exposure.folder / "exposure.json.corrupt-0123456789ab").write_text("{\"cases\": ")
        with self.assertRaises(suites.Unreadable) as raised:
            self.exposure._read()
        self.assertIn("quarantined", str(raised.exception))

    def test_an_interrupted_write_is_accepted(self):
        self.training()
        before = self.seal()
        with mock.patch.object(suites.Exposure, "_replace_records", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):  # stopped before the records were replaced
                self.training()
        self.assertEqual(self.seal()["sha256"], before["sha256"])
        self.assertIsNotNone(self.seal()["pending"])
        self.exposure._read()  # the records still match the seal
        real = suites.Exposure._store_seal
        calls = []

        def second_fails(exposure, seal):
            calls.append(seal)
            if len(calls) == 2:
                raise OSError("killed")
            return real(exposure, seal)

        with mock.patch.object(suites.Exposure, "_store_seal", second_fails):
            with self.assertRaises(OSError):  # stopped after the records were replaced, before the seal caught up
                later = self.training()
        records = self.exposure._read()  # the pending entry vouches for them
        self.assertEqual(self.seal()["pending"]["sha256"],
                         suites.hashlib.sha256(self.exposure.path.read_bytes()).hexdigest())
        self.training()  # the next write settles the seal
        self.assertIsNone(self.seal()["pending"])
        self.assertGreater(self.seal()["serial"], records["serial"])

    def test_concurrent_writers_keep_the_seal(self):
        errors: list[BaseException] = []

        def writer(i: int) -> None:
            try:
                s = settings_at(self.root / f"wt-w{i}")
                s.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
                store = suites.Store.of(s, "toyknap", self.problem)
                for j in range(5):
                    path = put(Path(s.root) / "train" / f"t{j}.json", knap(1000 + 10 * i + j, [i + 1, j + 1], [2, 3]))
                    store.register([Case(f"t{i}-{j}", str(path), 5, TRAIN)], run=f"toyknap/w{i}")
                    store.snapshot()
            except BaseException as error:  # noqa: BLE001 - reported below
                errors.append(error)

        threads = [threading.Thread(target=writer, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        records = self.exposure._read()
        self.assertEqual(len(records["cases"]), 20)
        self.assertEqual(self.seal()["serial"], records["serial"])
        self.assertEqual(self.seal("mirror"), self.seal())
        self.assertIsNone(self.seal()["pending"])


class RecoveryTests(SealFixture):
    def test_an_explicit_reset_then_the_stores_restore_a_deleted_history(self):
        seen = self.training()
        sealed = self.seal()
        self.exposure.path.unlink()
        self.assert_held(seen, "lost", "missing")
        fresh = self.exposure.reset(why="operator: exposure.json was deleted; rebuilding")
        self.assertEqual(fresh["cases"], {})
        self.assertEqual(fresh["reset"]["seal"]["serial"], sealed["serial"])
        self.assertEqual(fresh["reset"]["seal"]["counts"]["cases"], 1)
        self.assertGreater(self.seal()["serial"], sealed["serial"])
        self.assertEqual(self.seal()["how"], "reset")
        self.store_a.reconcile()  # worktree A's own store still holds its training rows
        self.assertIn("another worktree", self.freeze_copy(seen, "restored")["dropped"]["val-restored"])
        with self.assertRaises(ValueError):
            self.exposure.reset(why="again: the records are readable")

    def test_a_reset_keeps_whatever_the_held_file_still_knows(self):
        first = self.training()
        older = self.exposure.path.read_bytes()
        later = self.training()
        self.exposure.path.write_bytes(older)
        fresh = self.exposure.reset(why="operator: a backup was restored over the records")
        self.assertEqual(len(fresh["cases"]), 1)  # the older content is the base: nothing it knew is forgotten
        self.assertIn("seen before", self.freeze_copy(first, "kept")["dropped"]["val-kept"])
        self.store_a.reconcile()
        self.assertIn("seen before", self.freeze_copy(later, "back")["dropped"]["val-back"])

    def test_the_history_import_rebuilds_a_lost_history(self):
        seen = knap(81, [5, 1, 2], [2, 2, 9])
        old = self.root / "wt-old"
        run = old / "runs" / "toyknap" / "r9"
        put(run / "cases" / "train" / "generator.py", text=GEN_A)
        path = put(run / "cases" / "train" / "train-k0.json", seen)
        put(run / "evolution" / "job.json", {"slug": "toyknap", "cases": [row("train-k0", path, TRAIN)]})
        self.training()
        self.exposure.path.unlink()

        def run_import(**kw) -> dict:
            return suites.import_history(self.settings, [old], problems={"toyknap": self.problem}, log=lambda m: None,
                                         **kw)

        skipped = run_import()
        self.assertTrue(skipped["rows"][0]["status"].startswith("skipped: "), skipped["rows"])
        self.assertIn("missing", skipped["rows"][0]["status"])
        self.assertFalse(self.exposure.path.exists())
        dry = run_import(dry_run=True, rebuild="operator: lost exposure.json")
        self.assertEqual(dry["totals"]["added"], 1)
        self.assertFalse(self.exposure.path.exists())  # a dry run writes nothing
        report = run_import(rebuild="operator: lost exposure.json")
        self.assertEqual(report["totals"]["added"], 1)
        self.assertIn("lost exposure.json", report["rebuilt"]["toyknap"]["why"])
        self.assertIn("another worktree", self.freeze_copy(seen, "rebuilt")["dropped"]["val-rebuilt"])
        with self.assertRaises(suites.EmptySuite) as raised:  # and the lineage came back with it
            self.store_b.freeze(VALIDATION, self.fresh("cos"), run="toyknap/rb", minimum=3,
                                generator=self.generator("cos", GEN_A_COSMETIC))
        self.assertIn("related training variant", str(raised.exception))
        self.assertEqual(run_import(rebuild="again")["rebuilt"], {})  # readable: nothing to rebuild


class ScaleLineageTests(SealFixture):
    """Plan task 3: scale-ladder cases and disclosed regressions never reach a scored or final suite."""

    def scale_case(self, generator: str, data: dict) -> Case:
        """Worktree A's coordinator registers a scale case of the REVISED A6 generator, which sits in cases/scale/
        beside its cases (record_datasets registers TRAIN with the generator found beside each case)."""
        folder = Path(self.a.root) / "runs" / "toyknap" / "ra" / "cases" / "scale"
        put(folder / "generator.py", text=generator)
        path = put(folder / "scale-r1-k2-130050002.json", data)
        case = Case("scale-r1-k2-130050002", str(path), 5, TRAIN, expected={"feasible": True})
        self.assertEqual(suites.generator_version(case), digest(generator))
        self.store_a.register([case], run="toyknap/ra")
        return case

    def test_scale_cases_and_their_revised_generator_stay_out_of_scored_and_final_suites(self):
        data = knap(301, [3, 4, 5], [6, 7, 8])
        self.scale_case(GEN_A, data)
        for kind, label, code in ((VALIDATION, "same", GEN_A), (VALIDATION, "cosmetic", GEN_A_COSMETIC),
                                  (suites.FINAL, "final", GEN_A_COSMETIC)):
            with self.subTest(kind=kind, label=label), self.assertRaises(suites.EmptySuite) as raised:
                cases = self.fresh(label) if kind == VALIDATION else self.stressed(label)
                self.store_b.freeze(kind, cases, run="toyknap/rb", minimum=2,
                                    generator=self.generator(label, code) | ({"role": "a5:stress"} if kind == suites.FINAL
                                                                             else {}))
            self.assertIn("related training variant", str(raised.exception))
        # a renamed, key-reordered copy of the scale case is dropped as seen before; independent cases freeze
        frozen = self.store_b.freeze(VALIDATION, [self.copy_of(data, "val-scale-copy"), *self.fresh("indep")],
                                     run="toyknap/rb", minimum=3, generator=self.generator("indep", GEN_OTHER))
        self.assertIn("seen before", frozen["dropped"]["val-scale-copy"])
        self.assertIn("train", frozen["dropped"]["val-scale-copy"])
        self.assertEqual(len(frozen["cases"]), 3)

    def test_disclosed_regressions_stay_out_of_scored_and_final_suites(self):
        data = knap(302, [2, 5, 7], [9, 4, 3])
        folder = Path(self.a.root) / "runs" / "toyknap" / "ra" / "cases" / "regression"
        path = put(folder / "reg-disclosed.json", data)
        self.store_a.register([Case("reg-disclosed", str(path), 5, REGRESSION)], run="toyknap/ra")
        for kind in (VALIDATION, ADV_VALIDATION, suites.FINAL):
            with self.subTest(kind=kind):
                target = STRESS if kind == suites.FINAL else kind
                copy = replace(self.copy_of(data, f"{kind}-reg-copy"), kind=target)
                others = [replace(c, kind=target) for c in self.fresh(f"{kind}-ok", 2)]
                frozen = self.store_b.freeze(kind, [copy, *others], run="toyknap/rb", minimum=2,
                                             generator=self.generator(f"{kind}-ok", GEN_OTHER))
                self.assertIn("regression", frozen["dropped"][copy.name])
                self.assertEqual(len(frozen["cases"]), 2)

    def test_a5_covers_the_relevant_scales_with_its_own_generators(self):
        """A5's ordinary and adversarial suites reach size level 1 (its own generator's SIZE_MAX, the statement's
        largest realistic instance) by default, in fora.toml and in the module defaults alike, with as many cases as
        before (the paired planner's comparison estimate counts them)."""
        for kind in suites.SCORED_KINDS:
            with self.subTest(kind=kind):
                self.assertEqual(max(k["size"] for k in a5.SUITE_KNOBS[kind]), 1.0)
                configured = coordinator.config.load().data[kind]
                self.assertEqual(max(k["size"] for k in configured), 1.0)
                self.assertEqual(len(configured), len(a5.SUITE_KNOBS[kind]))
                self.assertEqual(len(configured), {VALIDATION: 4, ADV_VALIDATION: 3}[kind])


class FinalSuiteTests(SealFixture):
    """Final suites get the lineage and exposure checks of validation suites (before, `kind in SCORED_KINDS` skipped
    both for a final suite)."""

    def final_generator(self, code: str) -> dict:
        return {"role": "a5:stress", "family": "A5 stress generator (final knobs)", "version": digest(code),
                "fingerprint": FP(code)}

    def test_a_final_suite_from_a_training_generator_is_rejected(self):
        self.training(generator=GEN_A)
        for label, code in (("same", GEN_A), ("cosmetic", GEN_A_COSMETIC)):
            with self.subTest(label), self.assertRaises(suites.EmptySuite) as raised:
                self.store_b.freeze(suites.FINAL, self.stressed(label), run="toyknap/rb",
                                    generator=self.final_generator(code))
            self.assertIn("related training variant", str(raised.exception))
        frozen = self.store_b.freeze(suites.FINAL, self.stressed("indep"), run="toyknap/rb",
                                     generator=self.final_generator(GEN_OTHER))
        self.assertEqual(len(frozen["cases"]), 2)

    def test_the_fingerprint_is_computed_from_the_generator_path(self):
        self.training(generator=GEN_A)
        with self.assertRaises(suites.EmptySuite):
            self.store_b.freeze(suites.FINAL, self.stressed("path"), run="toyknap/rb",
                                generator=self.generator("final-cos", GEN_A_COSMETIC) | {"role": "a5:stress"})

    def test_a_final_suite_is_not_certified_while_exposure_is_unknown(self):
        self.training()
        self.exposure.path.unlink()
        with self.assertRaises(suites.EmptySuite) as raised:
            self.store_b.freeze(suites.FINAL, self.stressed("unknown"), run="toyknap/rb",
                                generator=self.final_generator(GEN_OTHER))
        self.assertIn("exposure unknown", str(raised.exception))
        rejected = self.store_b.suites(run="toyknap/rb", kind=suites.FINAL)[-1]
        self.assertEqual(rejected["status"], "rejected")
        self.assertIn("missing", rejected["exposure_unknown"])

    def test_a_typical_case_from_a_related_generator_is_dropped_alone(self):
        self.training(generator=GEN_A)
        stress, typical = self.stressed("fs", 2), self.stressed("ft", 1)
        made_by = {typical[0].name: self.generator("typical", GEN_A_COSMETIC)}  # A5's ordinary generator, say
        frozen = self.store_b.freeze(suites.FINAL, [*stress, *typical], run="toyknap/rb", made_by=made_by,
                                     generator=self.final_generator(GEN_OTHER))
        self.assertEqual(sorted(c.name for c in frozen["cases"]), sorted(c.name for c in stress))
        self.assertIn("related training variant", frozen["dropped"][typical[0].name])
        self.assertTrue(frozen["suite"]["sufficient"])
        # the shared record lists the extra generator, never the sealed case's name
        shared = self.shared()["suites"][frozen["suite"]["id"]]
        self.assertEqual(shared["generator"]["version"], digest(GEN_OTHER))
        self.assertNotIn(typical[0].name, json.dumps(self.shared()))

    def test_the_typical_generator_is_recorded_for_the_cases_it_made(self):
        stress, typical = self.stressed("gs", 2), self.stressed("gt", 1)
        made_by = {typical[0].name: self.generator("typical-ok", GEN_A_COSMETIC.replace("40", "43"))}
        frozen = self.store_b.freeze(suites.FINAL, [*stress, *typical], run="toyknap/rb", made_by=made_by,
                                     generator=self.final_generator(GEN_OTHER))
        self.assertEqual(len(frozen["cases"]), 3)
        rows = {r["name"]: r for r in frozen["suite"]["cases"]}
        self.assertEqual(rows[typical[0].name]["generator"]["version"], made_by[typical[0].name]["version"])
        self.assertNotIn("generator", rows[stress[0].name])
        lineage = self.shared()["generators"]
        self.assertIn(suites.FINAL, lineage[made_by[typical[0].name]["version"]]["roles"])
        self.assertIn(suites.FINAL, lineage[digest(GEN_OTHER)]["roles"])
        self.assertEqual([g["version"] for g in self.shared()["suites"][frozen["suite"]["id"]]["made_by"]],
                         [made_by[typical[0].name]["version"]])

    def test_final_suites_still_reject_renamed_and_permuted_training_inputs(self):
        seen = self.training()
        permuted = {"items": list(reversed(seen["items"])), "capacity": seen["capacity"]}
        copy = replace(self.scored("fin-copy", text=json.dumps(permuted)), kind=STRESS)
        frozen = self.store_b.freeze(suites.FINAL, [copy, *self.stressed("fin")], run="toyknap/rb",
                                     generator=self.final_generator(GEN_OTHER))
        self.assertIn("another worktree", frozen["dropped"]["fin-copy"])


class FinalSuiteC5Tests(unittest.TestCase):
    """C5 draws the final suite from A5's stress generator (the kit's) and, with `[data.suites] final_typical`, a
    typical case from A5's ordinary generator: both are checked against the training lineage."""

    def harness(self, *, stress_code: str, typical_code: str | None = None) -> Harness:
        h = Harness(self)
        h.kit = replace(h.kit, generator=stress_code)  # A5's private stress generator
        if typical_code is not None:
            default = h.mock_draw_suite.side_effect

            def draw(problem, kit, ctx, kind, *, draw, write=True, verifier=None, knobs=None, as_kind=None,
                     label=None, prefix=None, block=None):
                if as_kind is None:
                    return default(problem, kit, ctx, kind, draw=draw, write=write, verifier=verifier, knobs=knobs)
                path = put(h.tmp / "a5_private" / "suites" / "validation" / "generator.py", text=typical_code)
                case = Case(f"final{draw}-t-k0", h.variant(f"{ctx.run_dir.name}/typical{draw}"), 5, STRESS,
                            expected=h.witnessed(f"typical{draw}"))
                return [case], {"role": "a5:validation", "family": "A5 ordinary", "version": digest(typical_code),
                                "path": str(path)}

            h.mock_draw_suite.side_effect = draw
        return h

    def train_with(self, h: Harness, code: str) -> None:
        """Another worktree trained with a generator of this source: its training case is registered in the shared
        records of the harness's registry."""
        other = settings_at(h.tmp / "wt-trainer")
        other.extra["sections"]["registry"] = {"path": str(registry.location(h.ctx.settings))}
        folder = Path(other.root) / "runs" / "toyknap" / "rx" / "cases" / "train"
        put(folder / "generator.py", text=code)
        case = Case("train-x", str(put(folder / "train-x.json", knap(55, [3, 3], [1, 2]))), 5, TRAIN)
        suites.Store.of(other, "toyknap", h.problem).register([case], run="toyknap/rx")

    def test_c5_holds_when_its_stress_generator_made_training_cases(self):
        h = self.harness(stress_code=GEN_A)
        self.train_with(h, GEN_A_COSMETIC)  # a cosmetic variant of the kit's stress generator trained elsewhere
        state = coordinator.baseline_phase(h.problem, h.ctx)
        record = state["releases"][0]
        self.assertEqual((record["passed"], record["outcome"]), (False, "hold"))
        self.assertTrue(any("related training variant" in why for why in record["hold"]), record["hold"])
        self.assertEqual(state["datasets"]["stress_c5"][0]["cases"], [])

    def test_c5_drops_a_typical_case_from_a_related_generator_and_goes_on(self):
        h = self.harness(stress_code=GEN_OTHER, typical_code=GEN_A_COSMETIC)
        self.train_with(h, GEN_A)  # the typical generator's construction trained elsewhere (fingerprint match)
        state = coordinator.baseline_phase(h.problem, h.ctx)
        self.assertEqual(state["status"], "released", state["history"][-3:])
        entry = state["datasets"]["stress_c5"][0]
        self.assertEqual(entry["rejected_cases"], 1)
        final = suites.Store.of(h.ctx.settings, "toyknap", h.problem).suite(entry["suite"])
        self.assertEqual(len(final["cases"]), 2)
        self.assertEqual(final["generator"]["fingerprint"], FP(GEN_OTHER))
        self.assertTrue(any("related training variant" in why for why in final["dropped"].values()), final["dropped"])


if __name__ == "__main__":
    unittest.main()
