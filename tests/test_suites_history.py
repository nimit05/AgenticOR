"""Issue 09 (register of 21 December 2026): earlier training cases in the shared exposure history.

A normalized generator fingerprint (a cosmetic change of a training generator still makes related training variants),
the reconciliation of training writes that never reached the shared records (before anything is scored), and the
import of archived evolution jobs, restarts and run records across worktrees (`python -m fora.suites import-history`).
Offline, temporary folders only (the registry is a temporary folder too).

    starter/.venv/bin/python -B -m unittest tests.test_suites_history -v
"""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, registry, suites
from fora import problem as problem_loader
from fora.types import TRAIN, VALIDATION, Case, digest
from tests.support import FIXTURES, toy_problem
from tests.test_registry_evidence import knap
from tests.test_registry_submission import settings_at

GEN_A = '''"""Training generator of the toy knapsack (A6)."""
import random


def generate(seed, knobs):
    rng = random.Random(seed)
    size = int(4 + 6 * knobs.get("size", 0.5))
    items = [{"id": i, "weight": rng.randint(1, 20), "value": rng.randint(1, 30)} for i in range(size)]
    return {"capacity": 40, "items": items}
'''

# whitespace, comments, docstrings and consistently renamed variables: the same construction
GEN_A_COSMETIC = '''import random

# reformatted by a later attempt
def generate(s, k):
    """Draw one instance."""
    r = random.Random(s)   # seeded
    n = int(4 + 6 * k.get("size", 0.5))
    stuff = [
        {"id": j, "weight": r.randint(1, 20), "value": r.randint(1, 30)}
        for j in range(n)
    ]
    return {"capacity": 40, "items": stuff}
'''

GEN_A_CONSTANT = GEN_A.replace('"capacity": 40', '"capacity": 41')  # a changed constant: another generator

GEN_ADV = '''import random


class Maker:
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def build(self, size):
        return [{"id": i, "weight": self.rng.randint(5, 9), "value": 1} for i in range(size)]


def generate(seed, knobs):
    return {"capacity": 12, "items": Maker(seed=seed).build(8)}
'''

GEN_ADV_COSMETIC = '''import random


class Builder:
    """Adversarial items."""

    def __init__(self, s):
        self.source = random.Random(s)

    def make(self, count):
        return [{"id": x, "weight": self.source.randint(5, 9), "value": 1}
                for x in range(count)]


def generate(seed, knobs):
    return {"capacity": 12, "items": Builder(s=seed).make(8)}
'''

GEN_OLD = '''def generate(seed, knobs):
    return {"capacity": 5, "items": [{"id": 0, "weight": 1 + seed % 3, "value": 2}]}
'''

GEN_OTHER = '''def generate(seed, knobs):
    n = 3 + seed % 4
    return {"capacity": 7 * n, "items": [{"id": i, "weight": 1 + (i * seed) % 9, "value": 2 + i} for i in range(n)]}
'''


def put(path: Path, data=None, text: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text is not None else json.dumps(data))
    return path


def row(name: str, path: Path, kind: str) -> dict:
    return {"name": name, "path": str(path), "time_limit": 5, "kind": kind,
            "expected": {"feasible": True, "witness_objective": 1.0}}


class Fixture(unittest.TestCase):
    """A temporary registry, the current worktree (wt-new) and another worktree (wt-b) that freezes scored suites."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="fora-history-")).resolve()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.problem = toy_problem()
        self.settings = settings_at(self.root / "wt-new")
        self.b = settings_at(self.root / "wt-b")
        for s in (self.settings, self.b):
            s.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        self.store_b = suites.Store.of(self.b, "toyknap", self.problem)
        self.exposure = suites.Exposure.of(self.settings, "toyknap", self.problem)
        self.drawn = 0

    def shared(self) -> dict:
        return self.exposure._read()

    def scored(self, name: str, data=None, *, text: str | None = None) -> Case:
        where = Path(self.b.root) / "a5_private" / "val"
        put(where / f"{name}.json", data, text)
        put(where / f"{name}.witness.json", {"objective_value": 1.0, "chosen": [0]})
        return Case(name, str(where / f"{name}.json"), 5, VALIDATION, expected={
            "feasible": True, "witness": str(where / f"{name}.witness.json"), "witness_objective": 1.0})

    def generator(self, label: str, code: str) -> dict:
        path = put(Path(self.b.root) / "a5_private" / f"gen-{label}" / "generator.py", text=code)
        return {"role": "a5:validation", "family": "A5 ordinary", "version": digest(code), "path": str(path)}

    def fresh(self, prefix: str, count: int = 3) -> list[Case]:
        out = []
        for i in range(count):
            self.drawn += 1
            out.append(self.scored(f"{prefix}-{i}", knap(200 + self.drawn, [1, 2, self.drawn % 7 + 1], [3, 1, 2])))
        return out


class FingerprintTests(Fixture):
    def test_cosmetic_changes_share_a_fingerprint(self):
        fp = suites.generator_fingerprint
        self.assertNotEqual(digest(GEN_A), digest(GEN_A_COSMETIC))  # the version alone misses the variant
        self.assertIsNotNone(fp(GEN_A))
        self.assertEqual(fp(GEN_A), fp(GEN_A_COSMETIC))
        self.assertEqual(fp(GEN_ADV), fp(GEN_ADV_COSMETIC))
        self.assertNotEqual(fp(GEN_A), fp(GEN_A_CONSTANT))
        self.assertNotEqual(fp(GEN_A), fp(GEN_OTHER))
        self.assertNotEqual(fp(GEN_A), fp(GEN_ADV))
        self.assertIsNone(fp("def generate(:\n"))

    def test_a_registered_training_generator_refuses_its_cosmetic_variant(self):
        a = settings_at(self.root / "wt-a")
        a.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        folder = Path(a.root) / "runs" / "toyknap" / "ra" / "cases" / "train"
        put(folder / "generator.py", text=GEN_A)
        case = Case("train-k0", str(put(folder / "train-k0.json", knap(30, [3], [1]))), 5, TRAIN)
        suites.Store.of(a, "toyknap", self.problem).register([case], run="toyknap/ra")
        self.assertEqual(self.shared()["generators"][digest(GEN_A)]["fingerprint"], suites.generator_fingerprint(GEN_A))
        with self.assertRaises(suites.EmptySuite) as raised:
            self.store_b.freeze(VALIDATION, self.fresh("cos"), run="toyknap/rb", minimum=3,
                                generator=self.generator("cos", GEN_A_COSMETIC))
        self.assertIn("related training variant", str(raised.exception))
        self.assertIn("cosmetic", str(raised.exception))
        frozen = self.store_b.freeze(VALIDATION, self.fresh("oth"), run="toyknap/rb", minimum=3,
                                     generator=self.generator("oth", GEN_OTHER))
        self.assertEqual(len(frozen["cases"]), 3)
        self.assertEqual(frozen["suite"]["generator"]["fingerprint"], suites.generator_fingerprint(GEN_OTHER))

    def test_share_records_the_fingerprint_of_an_old_worktrees_training_generators(self):
        old = self.root / "wt-c"
        put(old / "runs" / "toyknap" / "rc" / "cases" / "adversarial" / "generator.py", text=GEN_ADV)
        kept = put(old / "elsewhere" / "adv-k0.json", knap(70, [2, 2], [5, 1]))
        suites.Store(old / "state" / "suites" / "toyknap", "toyknap").register(
            [Case("adv-k0", str(kept), 5, TRAIN)], run="toyknap/rc")  # written before sharing, no generator beside it
        suites.share(self.b, old / "state" / "suites", worktree="wt-c", problems={"toyknap": self.problem},
                     runs_dir=old / "runs", log=lambda m: None)
        self.assertEqual(self.shared()["generators"][digest(GEN_ADV)]["fingerprint"],
                         suites.generator_fingerprint(GEN_ADV))
        with self.assertRaises(suites.EmptySuite) as raised:
            self.store_b.freeze(VALIDATION, self.fresh("adv"), run="toyknap/rb", minimum=3,
                                generator=self.generator("adv", GEN_ADV_COSMETIC))
        self.assertIn("related training variant", str(raised.exception))


class HistoryImportTests(Fixture):
    """Two archived worktrees (copies at copy-wt1, copy-wt2) whose records point into ORIGINAL folders that are gone."""

    X = {0: knap(30, [3, 4, 5], [1, 2, 3]), 1: knap(31, [2, 7, 4], [4, 4, 1]), 2: knap(12, [5, 5, 6], [1, 1, 1]),
         3: knap(33, [9, 1], [3, 8]), 4: knap(52, [1, 2, 3, 4], [4, 3, 2, 1]), 5: knap(61, [6, 6], [2, 9])}
    SEALED = knap(90, [1, 1], [1, 7])

    def setUp(self):
        super().setUp()
        self.wt1, self.wt2 = self.root / "copy-wt1", self.root / "copy-wt2"
        orig1, orig2 = self.root / "orig-wt1", self.root / "orig-wt2"  # never created: the recorded paths are stale
        r1, o1 = self.wt1 / "runs" / "toyknap" / "r1", orig1 / "runs" / "toyknap" / "r1"
        put(r1 / "cases" / "train" / "generator.py", text=GEN_A)
        put(r1 / "cases" / "train" / "generator.json", {"kind": "train", "purpose": "diverse"})
        put(r1 / "cases" / "train" / "train-k0.json", self.X[0])
        put(r1 / "cases" / "train" / "train-k1.json", self.X[1])
        put(r1 / "cases" / "adversarial" / "generator.py", text=GEN_ADV)
        put(r1 / "cases" / "adversarial" / "kept" / "adv-train-k0.json", self.X[2])
        put(r1 / "cases" / "train-old" / "generator.py", text=GEN_OLD)  # made no imported row: possible lineage only
        put(r1 / "cases" / "train-hard1" / "records.json", {})
        put(r1 / "cases" / "train-hard1" / "train-hard1-k0.json", self.X[3])  # no generator.py: unresolved
        put(r1 / "cases" / "validation" / "validation-k0.json", self.SEALED)
        t0, t1 = (row("train-k0", o1 / "cases" / "train" / "train-k0.json", TRAIN),
                  row("train-k1", o1 / "cases" / "train" / "train-k1.json", TRAIN))
        adv = row("adv-train-k0", o1 / "cases" / "adversarial" / "kept" / "adv-train-k0.json", TRAIN)
        put(r1 / "evolution" / "job.json", {"slug": "toyknap", "cases": [
            row("tiny_instance", orig1 / "data" / "problems" / "toyknap" / "instances" / "tiny.json", "public"),
            t0, t1, adv]})
        put(r1 / "evolution" / "restart-1" / "job.json", {"slug": "toyknap", "cases": [
            t0, row("train-hard1-k0", o1 / "cases" / "train-hard1" / "train-hard1-k0.json", TRAIN)]})
        put(r1 / "state.json", {"slug": "toyknap", "cases": {
            "train": [t1, adv], "validation": [row("validation-k0", o1 / "cases" / "validation" / "validation-k0.json",
                                                   VALIDATION)]}})
        shutil.copytree(FIXTURES / "problems" / "toyknap", self.wt1 / "data" / "problems" / "toyknap")
        # worktree 2: duplicates of worktree 1 (renamed and key-reordered; list-permuted), a new case, an unreadable row
        # and a row recorded outside any runs/ folder that is still readable where it was recorded
        r2, o2 = self.wt2 / "runs" / "toyknap" / "r2", orig2 / "runs" / "toyknap" / "r2"
        put(r2 / "cases" / "train" / "generator.py", text=GEN_A_CONSTANT)
        put(r2 / "cases" / "train" / "t2-k0.json", text=json.dumps({"items": self.X[0]["items"], "capacity": 30.0},
                                                                   indent=2))
        put(r2 / "cases" / "train" / "t2-k1.json", {"capacity": 31, "items": list(reversed(self.X[1]["items"]))})
        put(r2 / "cases" / "train" / "t2-k2.json", self.X[4])
        self.outside = put(self.root / "elsewhere" / "ext-k0.json", self.X[5])
        put(r2 / "evolution" / "job.json", {"slug": "toyknap", "cases": [
            row(f"t2-k{i}", o2 / "cases" / "train" / f"t2-k{i}.json", TRAIN) for i in range(4)]
            + [row("ext-k0", self.outside, TRAIN)]})
        shutil.copytree(FIXTURES / "problems" / "toyknap", self.wt2 / "data" / "problems" / "toyknap")
        meta = json.loads((self.wt2 / "data" / "problems" / "toyknap" / "problem.json").read_text())
        meta["description"] = meta["description"] + " (an earlier statement)"
        (self.wt2 / "data" / "problems" / "toyknap" / "problem.json").write_text(json.dumps(meta))

    def run_import(self, *, dry_run: bool = False) -> dict:
        return suites.import_history(self.settings, [self.wt1, self.wt2], problems={"toyknap": self.problem},
                                     dry_run=dry_run, log=lambda m: None)

    def test_every_training_row_is_accounted_for_and_reimport_adds_nothing(self):
        dry = self.run_import(dry_run=True)
        self.assertFalse((self.root / "registry").exists(), "a dry run writes nothing")
        report = self.run_import()
        for got in (dry, report):
            totals = got["totals"]
            self.assertEqual(totals["training"], 12)
            self.assertEqual(totals["distinct"], 6)
            self.assertEqual(totals["added"], 6)
            self.assertEqual(totals["duplicates"], 5)
            self.assertEqual(totals["unreadable"], 1)
            self.assertEqual(totals["unresolved"], 2)
            self.assertEqual(totals["sealed_skipped"], 1)
            self.assertEqual(totals["not_training"], 1)
        self.assertEqual([(r["name"], r["status"]) for r in dry["rows"]],
                         [(r["name"], r["status"]) for r in report["rows"]])
        rows = {(Path(r["source"]).parent.name, r["name"]): r for r in report["rows"]}
        self.assertEqual(rows[("evolution", "train-k0")]["status"], "added")
        self.assertTrue(rows[("restart-1", "train-k0")]["status"].startswith("duplicate content of "))
        self.assertIn("evolution/job.json#train-k0", rows[("restart-1", "train-k0")]["status"])
        self.assertEqual(rows[("evolution", "t2-k1")]["record"], rows[("evolution", "train-k1")]["record"])  # permuted lists
        self.assertEqual(rows[("evolution", "t2-k3")]["status"], "unreadable")
        self.assertEqual(rows[("evolution", "tiny_instance")]["status"], "not a training row")
        self.assertNotIn("validation-k0", json.dumps(report))
        per_file = {f["source"]: f for f in report["files"]}
        self.assertEqual(per_file["runs/toyknap/r1/evolution/job.json"]["training"], 3)
        self.assertEqual(per_file["runs/toyknap/r1/state.json"]["sealed_skipped"], 1)
        # every readable training input is known to the shared records (re-rooted paths, the recorded outside path)
        shared = self.shared()
        files = [*(self.wt1 / "runs" / "toyknap" / "r1" / "cases").rglob("*-k*.json"),
                 *(self.wt2 / "runs" / "toyknap" / "r2" / "cases" / "train").glob("t2-k*.json"), self.outside]
        files = [f for f in files if "validation" not in f.name]
        self.assertEqual(len(files), 8)
        for path in files:
            key, record = suites._lookup(shared, suites.hashes(path))
            self.assertIsNotNone(record, path.name)
            self.assertIn("train", record["roles"])
        self.assertIsNone(suites._lookup(shared, suites.hashes(self.wt1 / "runs" / "toyknap" / "r1" / "cases"
                                                                / "validation" / "validation-k0.json"))[1])
        text = self.exposure.path.read_text()
        for absent in ("validation-k0", "orig-wt", "cases/", "train-k0.json"):
            self.assertNotIn(absent, text)
        # generators: version, fingerprint and family; the unresolved row records the run's training generators
        gens = shared["generators"]
        self.assertEqual(gens[digest(GEN_A)]["fingerprint"], suites.generator_fingerprint(GEN_A))
        self.assertIn("train", gens[digest(GEN_A)]["roles"])
        self.assertIn("adversarial", gens[digest(GEN_ADV)]["families"])
        history = shared["history"]
        self.assertEqual(len(history), 11)
        hard = [h for h in history.values() if h["name"] == "train-hard1-k0"][0]
        self.assertEqual(hard["lineage"], "unresolved")
        self.assertEqual({g["version"] for g in hard["possible"]}, {digest(GEN_A), digest(GEN_ADV), digest(GEN_OLD)})
        spec = registry.spec_digest(self.problem)
        first = [h for h in history.values() if h["name"] == "train-k0"][0]
        self.assertEqual((first["spec"], first["spec_changed"], first["run"], first["role"]),
                         (spec, False, "toyknap/r1", "train"))
        self.assertTrue([h for h in history.values() if h["name"] == "t2-k2"][0]["spec_changed"])
        # re-import: nothing added, the shared file is byte-identical
        before = self.exposure.path.read_bytes()
        again = self.run_import()
        self.assertEqual(again["totals"]["added"], 0)
        self.assertEqual(again["totals"]["history_added"], 0)
        self.assertEqual(again["totals"]["distinct"], 6)
        self.assertEqual(rows[("evolution", "train-k0")]["record"],
                         {(Path(r["source"]).parent.name, r["name"]): r for r in again["rows"]}
                         [("evolution", "train-k0")]["record"])
        self.assertIn("already recorded", {r["status"] for r in again["rows"]})
        self.assertEqual(self.exposure.path.read_bytes(), before)
        self.assertEqual(self.run_import(dry_run=True)["totals"]["added"], 0)

    def test_imported_training_cannot_become_scored_validation(self):
        self.run_import()
        renamed = self.scored("val-renamed", self.X[0])
        reordered = self.scored("val-reordered", text=json.dumps({"items": self.X[1]["items"], "capacity": 31}))
        frozen = self.store_b.freeze(VALIDATION, [renamed, reordered, *self.fresh("ok")], run="toyknap/rb",
                                     minimum=3, generator=self.generator("other", GEN_OTHER))
        self.assertEqual(sorted(c.name for c in frozen["cases"]), ["ok-0", "ok-1", "ok-2"])
        self.assertIn("another worktree", frozen["dropped"]["val-renamed"])
        self.assertIn("train", frozen["dropped"]["val-reordered"])
        for label, code in (("seed", GEN_A), ("cosmetic", GEN_A_COSMETIC), ("adv", GEN_ADV_COSMETIC),
                            ("unresolved-run", GEN_OLD)):
            with self.subTest(label), self.assertRaises(suites.EmptySuite) as raised:
                self.store_b.freeze(VALIDATION, self.fresh(label), run="toyknap/rb", minimum=3,
                                    generator=self.generator(label, code))
            self.assertIn("related training variant", str(raised.exception))
        # a genuinely different construction is independent
        frozen = self.store_b.freeze(VALIDATION, self.fresh("indep"), run="toyknap/rb", minimum=3,
                                     generator=self.generator("indep", GEN_OTHER.replace("7 * n", "9 * n + 1")))
        self.assertEqual(len(frozen["cases"]), 3)

    def test_the_label_check_drops_suites_frozen_before_the_import(self):
        renamed = self.scored("val-renamed", self.X[0])
        reordered = self.scored("val-reordered", text=json.dumps({"items": self.X[1]["items"], "capacity": 31}))
        plain = self.store_b.freeze(VALIDATION, [renamed, reordered, *self.fresh("ok")], run="toyknap/rb",
                                    minimum=3, generator=self.generator("other", GEN_OTHER))
        seed = self.store_b.freeze(VALIDATION, self.fresh("seed"), run="toyknap/rb", minimum=3,
                                   generator=self.generator("seed", GEN_A))
        cosmetic = self.store_b.freeze(VALIDATION, self.fresh("cos"), run="toyknap/rb", minimum=3,
                                       generator=self.generator("cos", GEN_A_COSMETIC))
        self.assertEqual(len(plain["cases"]) + len(seed["cases"]) + len(cosmetic["cases"]), 11)
        self.run_import()
        kept, dropped = suites.honest([*plain["cases"], *seed["cases"], *cosmetic["cases"]], self.store_b)
        self.assertEqual(sorted(c.name for c in kept), ["ok-0", "ok-1", "ok-2"])
        self.assertIn("also a train case", dropped["val-renamed"])
        self.assertIn("also a train case", dropped["val-reordered"])
        self.assertIn("related training variant", dropped["seed-0"])
        self.assertIn("cosmetic", dropped["cos-0"])
        self.assertIsNone(self.store_b.available(VALIDATION, run="toyknap/rb"))


class ReconcileTests(Fixture):
    def offline_and_online(self, name: str) -> tuple[suites.Store, suites.Store, object]:
        s = settings_at(self.root / name)
        s.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        folder = Path(s.state_dir) / "suites" / "toyknap"
        return suites.Store(folder, "toyknap"), suites.Store.of(s, "toyknap", self.problem), s

    def test_training_written_without_shared_records_reaches_them_before_scoring(self):
        offline, online, a = self.offline_and_online("wt-a")
        folder = Path(a.root) / "runs" / "toyknap" / "ra" / "cases" / "train"
        put(folder / "generator.py", text=GEN_A)
        seen = knap(44, [3, 4], [5, 5])
        offline.register([Case("train-k0", str(put(folder / "train-k0.json", seen)), 5, TRAIN)], run="toyknap/ra")
        self.assertEqual(offline.reconcile(), 0)  # nothing to reconcile with: no shared records
        self.assertIsNone(suites._lookup(self.shared(), suites.hashes(folder / "train-k0.json"))[1])
        suites.honest([], online)  # worktree A scores a comparison: its missing writes go first
        self.assertIn("train", suites._lookup(self.shared(), suites.hashes(folder / "train-k0.json"))[1]["roles"])
        self.assertEqual(online.reconcile(), 0)
        copy = self.scored("val-copy", text=json.dumps(seen, sort_keys=True, indent=1))
        frozen = self.store_b.freeze(VALIDATION, [copy, *self.fresh("ok")], run="toyknap/rb", minimum=3,
                                     generator=self.generator("other", GEN_OTHER))
        self.assertIn("another worktree", frozen["dropped"]["val-copy"])
        with self.assertRaises(suites.EmptySuite) as raised:  # the generator row went too, with its fingerprint
            self.store_b.freeze(VALIDATION, self.fresh("cos"), run="toyknap/rb", minimum=3,
                                generator=self.generator("cos", GEN_A_COSMETIC))
        self.assertIn("related training variant", str(raised.exception))

    def test_available_reconciles_first(self):
        offline, online, c = self.offline_and_online("wt-c")
        seen = put(Path(c.root) / "runs" / "toyknap" / "rc" / "cases" / "train" / "train-k0.json", knap(45, [1], [1]))
        offline.register([Case("train-k0", str(seen), 5, TRAIN)], run="toyknap/rc")
        self.assertIsNone(online.available(VALIDATION, run="toyknap/rc"))
        self.assertIsNotNone(suites._lookup(self.shared(), suites.hashes(seen))[1])


class CorruptExposureTests(Fixture):
    """Review P1 (21 December): a corrupt shared exposure file made every earlier training case look unseen, and the
    next write replaced it with an empty record. Exposure is UNKNOWN instead: the file is kept (a copy quarantined
    beside it), writes are refused, and no scored suite is certified independent until it is repaired or reset."""

    def training(self) -> tuple[dict, Path]:
        """Worktree A registers a training case in the shared records."""
        a = settings_at(self.root / "wt-a")
        a.extra["sections"]["registry"] = {"path": str(self.root / "registry")}
        seen = knap(46, [2, 3], [4, 4])
        path = put(Path(a.root) / "runs" / "toyknap" / "ra" / "cases" / "train" / "train-k0.json", seen)
        suites.Store.of(a, "toyknap", self.problem).register([Case("train-k0", str(path), 5, TRAIN)], run="toyknap/ra")
        self.assertIn("train", suites._lookup(self.shared(), suites.hashes(path))[1]["roles"])
        return seen, path

    def test_a_corrupt_exposure_file_never_lets_a_training_case_into_scored_validation(self):
        seen, train_path = self.training()
        early = self.store_b.freeze(VALIDATION, self.fresh("early"), run="toyknap/rb", minimum=3,
                                    generator=self.generator("other", GEN_OTHER))  # frozen while intact
        intact = self.exposure.path.read_bytes()
        corrupt = intact[:len(intact) // 2]  # a torn write
        self.exposure.path.write_bytes(corrupt)
        copy = self.scored("val-copy", text=json.dumps(seen, sort_keys=True, indent=1))  # the training input, renamed
        with self.assertRaises(suites.EmptySuite) as raised:  # freeze: no case is certified unseen
            self.store_b.freeze(VALIDATION, [copy, *self.fresh("ok")], run="toyknap/rb", minimum=3,
                                generator=self.generator("other", GEN_OTHER))
        self.assertIn("exposure unknown", str(raised.exception))
        rejected = self.store_b.suites(run="toyknap/rb")[-1]
        self.assertEqual(rejected["status"], "rejected")
        self.assertIn("exposure unknown", rejected["dropped"]["val-copy"])
        self.assertIn("corrupt", rejected["exposure_unknown"])
        # the corrupt file is kept as it was (never replaced by an empty record), a copy is quarantined beside it
        self.assertEqual(self.exposure.path.read_bytes(), corrupt)
        kept = sorted(self.exposure.folder.glob("exposure.json.corrupt-*"))
        self.assertEqual([p.read_bytes() for p in kept], [corrupt])
        with self.assertRaises(suites.Unreadable):  # every write is refused until repaired or reset
            with self.exposure.locked(write=True):
                pass
        # available: the suite frozen earlier is not handed out (nor rejected for good); the label check drops it
        self.assertIsNone(self.store_b.available(VALIDATION, run="toyknap/rb"))
        self.assertEqual(self.store_b.suite(early["suite"]["id"])["status"], "frozen")
        kept_cases, dropped = suites.honest(early["cases"], self.store_b)
        self.assertEqual(kept_cases, [])
        self.assertTrue(all("exposure unknown" in why for why in dropped.values()), dropped)
        # development-only uses go on: training lands in the local store, the corrupt file stays untouched
        more = put(Path(self.b.root) / "runs" / "toyknap" / "rb" / "cases" / "train" / "train-b0.json",
                   knap(47, [5], [5]))
        self.assertEqual(self.store_b.register([Case("train-b0", str(more), 5, TRAIN)], run="toyknap/rb"), 1)
        self.assertEqual(self.exposure.path.read_bytes(), corrupt)
        self.assertEqual(sorted(self.exposure.folder.glob("exposure.json.corrupt-*")), kept)
        # repaired: the records work as before (the earlier training case is seen, the local training row reconciled)
        self.exposure.path.write_bytes(intact)
        found = self.store_b.available(VALIDATION, run="toyknap/rb")
        self.assertEqual(found[0]["id"], early["suite"]["id"])
        self.assertEqual(len(suites.honest(early["cases"], self.store_b)[0]), 3)
        self.assertIn("train", suites._lookup(self.shared(), suites.hashes(more))[1]["roles"])
        copy = self.scored("val-copy-2", text=json.dumps(seen, sort_keys=True, indent=1))
        frozen = self.store_b.freeze(VALIDATION, [copy, *self.fresh("fine")], run="toyknap/rb", minimum=3,
                                     generator=self.generator("other", GEN_OTHER))
        self.assertIn("another worktree", frozen["dropped"]["val-copy-2"])
        self.assertEqual(len(frozen["cases"]), 3)

    def test_unlocatable_records_are_unknown_not_absent(self):
        self.assertIsNone(suites.Exposure.of(self.b, "nosuch", None))  # no specification: no shared records at all
        with mock.patch.object(registry, "spec_digest", side_effect=OSError("registry unreachable")):
            broken = suites.Exposure.of(self.b, "toyknap", self.problem)
        self.assertIsNotNone(broken)
        store = suites.Store(Path(self.b.state_dir) / "suites" / "toyknap", "toyknap", shared=broken)
        with self.assertRaises(suites.EmptySuite) as raised:
            store.freeze(VALIDATION, self.fresh("x"), run="toyknap/rb", minimum=3,
                         generator=self.generator("other", GEN_OTHER))
        self.assertIn("registry unreachable", str(raised.exception))

    def test_an_explicit_reset_keeps_the_corrupt_copy(self):
        self.training()
        with self.assertRaises(ValueError):  # readable records are never reset
            self.exposure.reset(why="nothing to reset")
        self.exposure.path.write_text("{\"cases\": ")
        fresh = self.exposure.reset(why="operator: restored nothing, start over")
        self.assertEqual(fresh["cases"], {})
        self.assertIn("operator", fresh["reset"]["why"])
        self.assertEqual(Path(fresh["reset"]["quarantined"]).read_text(), "{\"cases\": ")
        self.assertEqual(len(self.store_b.freeze(VALIDATION, self.fresh("new"), run="toyknap/rb", minimum=3,
                                                 generator=self.generator("other", GEN_OTHER))["cases"]), 3)
        with self.assertRaises(ValueError):  # readable records are never reset
            self.exposure.reset(why="again")


LIVE = Path(__file__).resolve().parents[2]  # the folder holding the worktrees and the shared registry
HISTORICAL_JOBS = ["AgenticOR-five/runs/*/20261220-*/evolution/job.json",
                   "AgenticOR-five-select/runs/stocksim2026/20261220-153303/evolution/restart-1/job.json"]


def historical_jobs() -> list[Path]:
    found = []
    for pattern in HISTORICAL_JOBS:
        found += sorted(LIVE.glob(pattern))
    return found


@unittest.skipUnless(len(historical_jobs()) == 11 and (FIXTURES.parent.parent / "data" / "problems").is_dir(),
                     "needs the live run snapshot of 20 December 2026 (11 archived evolution jobs) and data/")
class HistoricalTrainingRowsTests(unittest.TestCase):
    """Plan task 8 (issue 09): the 28 TRAIN rows of the eleven archived evolution jobs of 20 December 2026 (ten
    runs/*/20261220-*/evolution/job.json and the StockSim restart of the -select worktree) are all accounted for in
    the shared exposure records, each with resolved or quarantined (unresolved, every possible generator recorded)
    lineage, and re-importing adds nothing. The live folders are only read: the jobs and the case files and
    generators they name are copied into a temporary tree, and the registry is a temporary folder."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fora-history-live-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        env = mock.patch.dict(os.environ, {"FORA_REGISTRY": str(self.tmp / "registry")})
        env.start()
        self.addCleanup(env.stop)
        self.roots = {}
        for job in historical_jobs():
            relative = job.relative_to(LIVE)
            worktree = relative.parts[0]
            root = self.roots.setdefault(worktree, self.tmp / worktree)
            target = root / Path(*relative.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(job, target)
            run = next(parent for parent in job.parents if parent.parent.parent.name == "runs")
            for generator in [*run.glob("cases/*/generator.py"), *run.glob("cases/*/generator.json")]:
                copy = root / generator.relative_to(LIVE / worktree)  # the run's own generators: possible lineage
                copy.parent.mkdir(parents=True, exist_ok=True)
                if not copy.exists():
                    shutil.copyfile(generator, copy)
            for row in json.loads(job.read_text()).get("cases") or []:
                if row.get("kind") != "train" or not row.get("path"):
                    continue
                source = Path(row["path"])
                inside = source.relative_to(LIVE / worktree)
                for path in (source, *(folder / name for folder in (source.parent, source.parent.parent)
                                       for name in ("generator.py", "generator.json"))):
                    if path.is_file():
                        copy = root / path.relative_to(LIVE / worktree)
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        if not copy.exists():
                            shutil.copyfile(path, copy)
                self.assertTrue((root / inside).is_file())
        self.settings = config.load(overrides={"run": {"docker": False}})
        self.settings.root = self.tmp
        data = FIXTURES.parent.parent / "data" / "problems"
        slugs = {json.loads(j.read_text())["slug"] for j in historical_jobs()}
        self.problems = {slug: problem_loader.load(data / slug) for slug in slugs}

    def run_import(self, *, dry_run: bool) -> dict:
        roots = sorted(self.roots.values())
        return suites.import_history(self.settings, roots, problems=self.problems, dry_run=dry_run,
                                     worktree_label=[r.name for r in roots], log=lambda m: None)

    def test_all_28_rows_are_accounted_for_with_lineage_and_reimport_adds_nothing(self):
        dry = self.run_import(dry_run=True)
        self.assertFalse((self.tmp / "registry").exists(), "a dry run writes nothing")
        report = self.run_import(dry_run=False)
        for got in (dry, report):
            totals = got["totals"]
            self.assertEqual(totals["training"], 28, totals)
            self.assertEqual(totals["unreadable"], 0, totals)
            self.assertEqual(totals["added"] + totals["duplicates"], 28, totals)
        training = [r for r in report["rows"] if r["status"] != "not a training row"]
        self.assertEqual(len(training), 28)
        for row in training:
            self.assertTrue(row["status"] == "added" or row["status"].startswith("duplicate content of "), row)
        # every row's input is known to the shared exposure records of its problem, with the train role
        for slug, problem in self.problems.items():
            shared = suites.Exposure.of(self.settings, slug, problem)._read()
            history = list((shared or {}).get("history", {}).values())
            self.assertTrue(history, slug)
            for entry in history:
                self.assertIn(entry["lineage"], ("resolved", "unresolved"))
                if entry["lineage"] == "unresolved":  # quarantined: every possible training generator recorded
                    self.assertTrue(entry.get("possible"), entry)
        again = self.run_import(dry_run=False)
        self.assertEqual((again["totals"]["added"], again["totals"]["history_added"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
