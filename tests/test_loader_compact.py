"""Compact serialization of the fixed loader and the requalification of solvers whose answers were too large
(reviewer P0: "fix compact serialization and independently requalify affected solvers"), offline: the composed
programs run with the algorithm environment's interpreter, temporary registries, the paired fixture
(tests.test_paired.Paired: the production C5 and release approval with only the model transport faked), no Docker,
no model.

    starter/.venv/bin/python -m unittest discover -s tests -t . -p 'test_loader_compact.py' -v

The current loader (engine.LOADER, "compact-1") writes the answer as compact JSON; the loader it replaced is kept as
"legacy-2", so every earlier release still reproduces byte for byte. A recorded solver whose failure was an answer over
the 16 MiB limit is never changed, un-suspended or made eligible: its editable source is recomposed with the current
loader into NEW bytes awaiting qualification (registry.requalify_loader, also at a paired run's pin), which only a
comparison can qualify and only a win with C5's independent review can publish.
"""

import ast
import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fora import config, coordinator, engine, registry, wrappers
from fora import release as releases
from fora.agents import a5_checker as a5
from fora.types import PASS, REGRESSION, TOO_LARGE, Candidate, Case
from tests.support import FIXTURES, ROOT, algo_python, registry_as_of, toy_problem
from tests.test_coord_flow import formulation
from tests.test_dispositions import tree
from tests.test_paired import ASTRA, OPUS, Paired, tagged
from tests.test_paired_archived import row_of
from tests.test_registry_submission import settings_at
from tests.test_release_path import bindings

BODY = 'def solve(instance, time_limit_s):\n    return {"objective_value": 1.5, "chosen": [0, 2]}\n'
# Golden hashes computed with fora/engine.py of commit f730a31 (before the compact loader): BODY composed with that
# build's "current" loader (now "legacy-2") and with "legacy-1", and that build's LOADER text itself.
BEFORE_CURRENT = "c278ebdbb6fcefdc0b6c967db2cb9d440ed988c185c2bb54c181c280e26426ab"
BEFORE_LEGACY_1 = "d67bd4e102b8b31685f8fd3911634d28aa2e8c876a7befebda6dd877eb29bdb2"
BEFORE_LOADER_TEXT = "715b63a5f4c48ca2c45b6cf8d06ce60944a1730ebb80a46f31f673acde73ea43"
SPACED_DUMP = "json.dump(solution, file, default=plain, allow_nan=False)"  # the legacy-2 loader's write

ANSWER_BODY = '''class Vector:
    """Stands for a numpy array: the loader's `plain` default serializes it through tolist()."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


def solve(instance, time_limit_s):
    return {"objective_value": 12.25, "chosen": [0, 1, 2], "routes": [{"id": 1, "stops": Vector([3, 4])}],
            "label": "a, b: c"}
'''
ANSWER = {"objective_value": 12.25, "chosen": [0, 1, 2], "routes": [{"id": 1, "stops": [3, 4]}], "label": "a, b: c"}


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def run_composed(test: unittest.TestCase, text: str) -> tuple[int, bytes | None]:
    """Run a composed solve.py the way the official sandbox does; (exit code, the answer file's bytes or None)."""
    folder = Path(tempfile.mkdtemp(prefix="fora-loader-"))
    test.addCleanup(shutil.rmtree, folder, ignore_errors=True)
    (folder / "solve.py").write_text(text)
    instance = toy_problem().public[0].path
    out = folder / "answer.json"
    done = subprocess.run([algo_python(), str(folder / "solve.py"), "--problem", "toyknap", "--instance", instance,
                           "--output", str(out), "--time-limit", "5"], capture_output=True, text=True, timeout=60)
    return done.returncode, (out.read_bytes() if out.is_file() else None)


class CompactLoaderTests(unittest.TestCase):
    def test_the_current_loader_writes_compact_json(self):
        code, data = run_composed(self, engine.compose(ANSWER_BODY))
        self.assertEqual(code, 0)
        self.assertEqual(data, json.dumps(ANSWER, separators=engine.COMPACT_SEPARATORS).encode())
        self.assertEqual(json.loads(data), ANSWER)  # numpy-like values through `plain`, strings untouched
        text = data.decode().replace('"a, b: c"', "")
        self.assertNotIn(", ", text)  # no space after a separator, no indentation, no newline
        self.assertNotIn(": ", text)
        self.assertNotIn("\n", text)

    def test_the_spaced_loader_of_earlier_releases_writes_the_same_answer_larger(self):
        code, spaced = run_composed(self, engine.compose(ANSWER_BODY, loader="legacy-2"))
        self.assertEqual(code, 0)
        self.assertEqual(spaced, json.dumps(ANSWER).encode())  # exactly what releases before the change wrote
        _, compact = run_composed(self, engine.compose(ANSWER_BODY))
        self.assertEqual(json.loads(spaced), json.loads(compact))
        self.assertLess(len(compact), len(spaced))

    def test_nan_is_refused_and_no_partial_answer_is_left(self):
        body = 'def solve(instance, time_limit_s):\n    return {"objective_value": float("nan"), "chosen": []}\n'
        code, data = run_composed(self, engine.compose(body))
        self.assertNotEqual(code, 0)  # allow_nan=False: NaN is not JSON
        self.assertIsNone(data)  # serialized before the output file is opened: nothing half-written

    def test_the_loader_binds_no_module_global_but_its_own_function(self):
        tree_ = ast.parse(engine.LOADER)
        guard = next(n for n in tree_.body if isinstance(n, ast.If))
        bound = {t.id for n in guard.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        defined = [n.name for n in guard.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        self.assertEqual((bound, defined), (set(), ["_fora_main"]))
        self.assertIn('separators=(",", ":")', engine.LOADER)
        self.assertIn("allow_nan=False", engine.LOADER)
        self.assertIn("default=plain", engine.LOADER)
        self.assertNotIn("indent", engine.LOADER)

    def test_earlier_releases_still_reproduce_byte_for_byte(self):
        self.assertEqual(sha(engine.compose(BODY, loader="legacy-2")), BEFORE_CURRENT)
        self.assertEqual(sha(engine.compose(BODY, loader="legacy-1")), BEFORE_LEGACY_1)
        self.assertEqual(sha(engine.LEGACY_LOADERS["legacy-2"]), BEFORE_LOADER_TEXT)
        self.assertNotEqual(sha(engine.compose(BODY)), BEFORE_CURRENT)  # a new candidate gets the compact loader
        for name in engine.LOADERS:
            text = engine.compose(BODY, loader=name)
            self.assertEqual(engine.loader_of(text), name)
            self.assertEqual(text.count(engine.MAIN_GUARD), 1)
            self.assertEqual(coordinator.recovered_body(text), BODY.rstrip())  # the mechanical recovery, every loader
        self.assertEqual(len(set(engine.LOADERS.values())), len(engine.LOADERS))
        self.assertEqual((engine.loader_version("current"), engine.loader_version("legacy-2")),
                         (engine.LOADER_VERSION, "legacy-2"))

    def test_seeded_reruns_work_with_the_compact_and_the_spaced_loader(self):
        body = 'def solve(instance, time_limit_s, seed=0):\n    return {"objective_value": seed, "chosen": []}\n'
        for name in ("current", "legacy-2"):
            text = engine.compose(body, seed=7, loader=name)
            self.assertIn("solution = solve(instance, int(args.time_limit), seed=7)", text)
            code, data = run_composed(self, text)
            self.assertEqual((code, json.loads(data)["objective_value"]), (0, 7))


# Plan task 2: the earlier pipeline's composition (fora.wrappers "legacy-generate-cuts-1"): its generate_cuts hook, the
# body (no trailing newline, as the archived files have it) and the starter toolkit's DATA_LOADER. The body calls the
# hook, so a recovered source must keep it.
LEGACY_BODY = '''import time


def solve(instance, time_limit_s):
    cuts = generate_cuts(instance)
    chosen = [0, 2] if not cuts else []
    return {"objective_value": 1.5, "chosen": chosen, "cuts": len(cuts)}'''
LEGACY_MODULE = ("\n\n\n# EVOLVE-BLOCK-START\ndef generate_cuts(instance):\n    return [(\"x\", 1)]\n"
                 "# EVOLVE-BLOCK-END")  # a later cut module overriding the default hook, as three archives carry one
# The ten archived solvers of the live registry composed by the earlier pipeline (the only legacy-format bytes in the
# registry, the saved runs and the submissions at review time, 22 December 2026): problem -> full SHA-256.
LIVE_REGISTRY = ROOT.parent / "registry"
TEN_LEGACY = {
    "2791bcb348dff2247fb3180ac2f2c64aa532bdc8f7eec35540e3c26c4bba37fa": "barnhart2000",
    "a16959bcc040267510bf93ed07e6c6cbf142d96dd165d0fc96e595685e9b8ee9": "bodur2017",
    "f73c83f44ad5fcc619e18f51bb5fa5d7fd22eb17c23492902e996f984a89a348": "cordeau2006",
    "5908e76f0e8b6e1b7339a39a444a6c17b1fc813b1a215af501d9f3d5c1ff2002": "fischetti1998",
    "962ee86d5a775b8bbdd4b293a2fcf8380359e52b06e9d6de03d209cfff535487": "hoffman1993",
    "b92a9c46c45609302b5599f3e6ce79189f31169e2bb62fb9bdbe10759e21f24a": "hoffman1993",
    "25ffde5aab9b7d91ffa82b335d0fd558dcef5aa9333a1bfa1db1c2439a532155": "nagy2015",
    "013e294bbeb17aa1a9a1fbd170235f5702fbfe56b37be1e5282d994dd94c1587": "stocksim2026",
    "f3246e824cc76e873535835c51711829461042a1ee7837f66d6b6ee5d38a0b01": "stocksim2026",
    "b4987960c8bdee896e40be919b0e3a7ccabd71da1f64b4c9cc7c5d8bcdcdae2b": "wang2019_lmts",
}


def legacy(body: str = LEGACY_BODY) -> str:
    return wrappers.LEGACY_CUT_HOOK + body + wrappers.STARTER_DATA_LOADER


class LegacyWrapperTests(unittest.TestCase):
    """fora.wrappers: the versioned table of known wrapper formats, exact recomposition, refusals."""

    def test_the_table_is_versioned_and_its_fixed_texts_are_frozen(self):
        from frontieror.tools import DATA_LOADER  # the starter toolkit's loader: recognition reads it frozen

        self.assertEqual(wrappers.STARTER_DATA_LOADER, DATA_LOADER)
        table = wrappers.table()
        self.assertEqual(table["version"], 1)
        self.assertEqual([f["name"] for f in table["formats"]],
                         ["fora-compact-1", "fora-legacy-2", "fora-legacy-1", "legacy-generate-cuts-1"])
        digests = {f["name"]: f["digest"] for f in table["formats"]}
        self.assertEqual(sha(wrappers.LEGACY_CUT_HOOK + "\0" + wrappers.STARTER_DATA_LOADER),
                         digests["legacy-generate-cuts-1"])
        self.assertEqual(len(set(digests.values())), 4)
        self.assertEqual(wrappers.BY_NAME["legacy-generate-cuts-1"].hooks, ("generate_cuts",))

    def test_a_legacy_file_is_recognized_and_recomposes_to_the_exact_bytes(self):
        for body in (LEGACY_BODY, LEGACY_BODY + LEGACY_MODULE):
            text = legacy(body)
            found = wrappers.recognize(text.encode(), sha256=sha(text))
            self.assertEqual((found["outcome"], found["format"], found["loader"]),
                             ("recognized", "legacy-generate-cuts-1", None), found["why"])
            self.assertEqual(found["body"], body)
            self.assertEqual(found["recomposed_sha256"], sha(text))
            self.assertEqual(wrappers.compose(found["format"], found["body"]), text)
            # the editable source keeps the legacy hook (the body calls it); fora composes it under its own harness
            self.assertEqual(found["source"], wrappers.LEGACY_CUT_HOOK + body)
            self.assertEqual(coordinator.recovered_body(text), found["source"])
            code, original = run_composed(self, text)
            code2, recomposed = run_composed(self, engine.compose(found["source"]))
            self.assertEqual((code, code2), (0, 0))
            self.assertEqual(json.loads(recomposed), json.loads(original))  # the same answer, written compactly
            self.assertEqual(json.loads(original)["cuts"], 1 if LEGACY_MODULE in body else 0)
        for name in engine.LOADERS:  # fora's own formats through the same table
            found = wrappers.recognize(engine.compose(BODY, loader=name))
            self.assertEqual((found["format"], found["source"]), (f"fora-{engine.loader_version(name)}", BODY.rstrip()))

    def test_a_changed_byte_a_wrong_hash_double_wrapping_and_ambiguity_are_refused(self):
        text = legacy()
        recorded = sha(text)
        changed = text.replace("[0, 2]", "[0, 3]")
        self.assertEqual(wrappers.recognize(changed, sha256=recorded)["outcome"], "mismatch")  # a changed byte
        self.assertIsNone(wrappers.source_of(changed, sha256=recorded))
        self.assertEqual(wrappers.recognize(text, sha256="0" * 64)["outcome"], "mismatch")
        self.assertEqual(wrappers.recognize(text[:-2] + "\n")["outcome"], "unknown")  # a footer one byte off
        self.assertEqual(wrappers.recognize(engine.DEFAULT_HOOKS + LEGACY_BODY + wrappers.STARTER_DATA_LOADER)["outcome"],
                         "unknown")  # one format's header with another's footer
        self.assertEqual(wrappers.recognize(legacy(text))["outcome"], "double-wrapped")
        self.assertEqual(wrappers.recognize(legacy(wrappers.LEGACY_CUT_HOOK + LEGACY_BODY))["outcome"], "double-wrapped")
        nested = engine.DEFAULT_HOOKS + text + "\n" + engine.LOADER  # fora's harness around a whole legacy file
        self.assertEqual(wrappers.recognize(nested)["outcome"], "double-wrapped")
        self.assertIsNone(coordinator.recovered_body(nested))
        self.assertEqual(wrappers.recognize(legacy("\n  "))["outcome"], "empty")
        twin = wrappers.Wrapper(name="twin", header=wrappers.LEGACY_CUT_HOOK, footer=wrappers.STARTER_DATA_LOADER,
                                hooks=("generate_cuts",), origin="test")
        with mock.patch.object(wrappers, "FORMATS", (*wrappers.FORMATS, twin)):
            found = wrappers.recognize(text)
        self.assertEqual((found["outcome"], found["matches"]), ("ambiguous", ["legacy-generate-cuts-1", "twin"]))
        self.assertEqual(wrappers.recognize(b"\xff\xfe")["outcome"], "unreadable")

    def test_a_too_large_legacy_record_is_recomposed_under_fora_hooks_with_its_own_hook_kept(self):
        """Plan task 9: the earlier pipeline's bytes recompose too. Everything of the original before its loader (its
        generate_cuts hook and the body) is kept verbatim; fora's fixed hooks come first and the compact loader last.
        The new bytes await qualification; the original stays suspended and immutable."""
        for body in (LEGACY_BODY, LEGACY_BODY + LEGACY_MODULE):
            r = Registry(self)
            text = legacy(body)
            registry.import_candidate(r.settings, r.key, text.encode(), provenance={
                "source": "an old submission", "authorship": registry._authorship([ASTRA], ["its call records"])})
            r.fail(sha(text), r.case("legacy"), TOO_LARGE)
            expected = engine.compose(wrappers.LEGACY_CUT_HOOK + body)
            before = tree(registry.location(r.settings))
            row = {x["sha256"]: x for x in registry.requalify_loader(r.settings, r.key, dry_run=True)}[sha(text)]
            self.assertEqual(tree(registry.location(r.settings)), before)  # the dry run writes nothing
            self.assertEqual((row["outcome"], row["source"], row["loader_from"], row["new_sha256"]),
                             ("would record", "recovered body", "legacy-generate-cuts-1", sha(expected)), row["why"])
            view0 = registry.view(r.settings, r.key)
            original0 = tree(registry.record_dir(r.settings, r.key, sha(text)))
            row = {x["sha256"]: x for x in registry.requalify_loader(r.settings, r.key)}[sha(text)]
            new = row["new_sha256"]
            self.assertEqual(row["outcome"], "recorded", row["why"])
            stored = registry.solver_bytes(r.settings, r.key, new).decode()
            self.assertEqual(stored, expected)
            kept = text[:-len(wrappers.STARTER_DATA_LOADER)]  # the original before its loader: hook and body
            self.assertEqual(stored, engine.DEFAULT_HOOKS + kept + "\n" + engine.LOADER)
            self.assertEqual(wrappers.compose("legacy-generate-cuts-1", body), text)  # the original still reproduces
            evidence = json.loads((registry.record_dir(r.settings, r.key, new) / "evidence" /
                                   registry.RECOMPOSED).read_text())
            self.assertEqual((evidence["format"], evidence["identical_before_loader"], evidence["prefix_sha256"]),
                             ("legacy-generate-cuts-1", False, sha(kept)))
            self.assertEqual(evidence["prepended"]["sha256"], sha(engine.DEFAULT_HOOKS))
            cand = Candidate.from_dict(json.loads((registry.record_dir(r.settings, r.key, new) / "parent" /
                                                   "candidate.json").read_text()))
            self.assertEqual(engine.compose(cand.solver, cand.strengthening), stored)  # its editable source
            self.assertEqual(registry.record(r.settings, r.key, new)["info"]["authorship"]["models"], [ASTRA])
            check = registry.verify_recomposition(r.settings, r.key, new)
            self.assertTrue(check["ok"], check["why"])
            view = registry.view(r.settings, r.key)
            self.assertIn(new, view["awaiting"])
            self.assertNotIn(new, view["eligible"] + view["qualified"])  # never eligible through recomposition
            self.assertIn(sha(text), view["suspended"])  # the original: untouched, still suspended
            self.assertEqual((view["generation"], view["token"]), (view0["generation"], view0["token"]))
            after = tree(registry.record_dir(r.settings, r.key, sha(text)))
            self.assertEqual({k: v for k, v in after.items() if not k.startswith("attachments")},
                             {k: v for k, v in original0.items() if not k.startswith("attachments")})
            # the same answer, written compactly; the hook the body calls is still the original's
            code, original = run_composed(self, text)
            code2, recomposed = run_composed(self, stored)
            self.assertEqual((code, code2), (0, 0))
            self.assertEqual(json.loads(recomposed), json.loads(original))
            self.assertLess(len(recomposed), len(original))

    def test_a_recomposition_that_would_change_what_the_solver_reads_is_refused(self):
        """The fixed text that changes (fora's hooks put in front, the loader replaced) must bind no name the solver
        reads: the earlier loader binds module globals (args, parser, ...) that a solve() could read at call time."""
        reads_args = LEGACY_BODY.replace("cuts = generate_cuts(instance)", "cuts = generate_cuts(instance) + [args]")
        reads_hook = LEGACY_BODY.replace("cuts = generate_cuts(instance)", "cuts = separate(instance, None, 0)")
        for body, name in ((reads_args, "args"), (reads_hook, "separate")):
            found = wrappers.recompose(legacy(body))
            self.assertEqual(found["outcome"], "unsafe", found["why"])
            self.assertIn(name, found["rebound"])
            self.assertIsNone(found["text"])
        found = wrappers.recompose(legacy())
        self.assertEqual((found["outcome"], found["rebound"]), ("recomposable", []))
        compact = wrappers.recompose(engine.compose(BODY))
        self.assertEqual(compact["outcome"], "current loader")  # nothing to recompose
        spaced = wrappers.recompose(engine.compose(BODY, loader="legacy-1"))
        self.assertEqual((spaced["outcome"], spaced["identical_before_loader"], spaced["text"]),
                         ("recomposable", True, engine.compose(BODY)))
        self.assertEqual(wrappers.recompose(legacy()[:-3])["outcome"], "unknown")  # never guessed
        r = Registry(self)
        text = legacy(reads_args)
        registry.import_candidate(r.settings, r.key, text.encode(), provenance={"source": "an old submission"})
        r.fail(sha(text), r.case("legacy"), TOO_LARGE)
        row = {x["sha256"]: x for x in registry.requalify_loader(r.settings, r.key)}[sha(text)]
        self.assertEqual(row["outcome"], "not recoverable")
        self.assertIn("args", row["why"])
        self.assertEqual(registry.view(r.settings, r.key)["awaiting"], [])

    def test_the_exact_byte_check_rederives_a_recomposition_and_refuses_a_changed_one(self):
        """registry.verify_recomposition re-derives the new bytes from the ORIGINAL's stored bytes by the same route;
        a recomposition that does not match is never offered to a comparison (archived_versions excludes it)."""
        r = Registry(self)
        big = r.solver("big")
        r.fail(big, r.case("big"), TOO_LARGE)
        new = {x["sha256"]: x for x in registry.requalify_loader(r.settings, r.key)}[big]["new_sha256"]
        self.assertTrue(registry.verify_recomposition(r.settings, r.key, new)["ok"])
        offered = {e["sha256"]: e for e in coordinator.archived_versions(r.settings, r.key, set())}
        self.assertNotIn("excluded", offered[new])
        self.assertEqual((offered[new]["recomposed_from"], offered[new]["exact"]["ok"]), (big, True))
        # a record that claims to be a recomposition of `big` but holds other bytes
        forged = engine.compose(tagged("big") + "\n# changed\n")
        registry.save_record(r.settings, r.key, forged.encode(), info={
            "origin": "A2", "recomposed_from": big, "loader": engine.LOADER_VERSION, "candidate": None})
        with registry.locked(r.settings, r.key):
            cands = registry._candidates(r.folder)
            cands[sha(forged)] = {"status": registry.AWAITING, "since": 1.0, "why": "test"}
            registry._write_json(r.folder / registry.CANDIDATES, cands)
        check = registry.verify_recomposition(r.settings, r.key, sha(forged))
        self.assertFalse(check["ok"])
        self.assertIn("differ", check["why"])
        offered = {e["sha256"]: e for e in coordinator.archived_versions(r.settings, r.key, set())}
        self.assertIn("exact-byte check", offered[sha(forged)]["excluded"])
        self.assertFalse(registry.verify_recomposition(r.settings, r.key, big)["ok"])  # not a recomposition at all


@unittest.skipUnless(all((LIVE_REGISTRY / slug).is_dir() for slug in set(TEN_LEGACY.values())),
                     "the live registry snapshot is not beside this worktree")
class LiveLegacyHashesTests(unittest.TestCase):
    """Read only: every legacy-format record of the live registry is one of the ten, and each reproduces exactly. Any
    other record is recognized too, or is a recomposition (fora's loader around a legacy file, header and all), whose
    recorded candidate reproduces its bytes."""

    def test_the_ten_legacy_hashes_reproduce_exactly(self):
        found = {}
        for path in sorted(LIVE_REGISTRY.glob("*/*/records/*/solve.py")):
            data = path.read_bytes()
            rec = wrappers.recognize(data, sha256=path.parent.name)
            if rec["outcome"] == "double-wrapped":
                info = json.loads((path.parent / "record.json").read_text())["info"]
                self.assertIn(info.get("recomposed_from"), TEN_LEGACY, path)
                cand = Candidate.from_dict(json.loads((path.parent / "parent" / "candidate.json").read_text()))
                self.assertEqual(engine.compose(cand.solver, cand.strengthening).encode(), data, path)
                original = (path.parent.parent / info["recomposed_from"] / "solve.py").read_text()
                kept = original.removesuffix(wrappers.STARTER_DATA_LOADER)
                self.assertNotEqual(kept, original)
                self.assertEqual(data.decode(), engine.DEFAULT_HOOKS + kept.rstrip() + "\n" + engine.LOADER, path)
                continue
            self.assertEqual(rec["outcome"], "recognized", f"{path}: {rec['why']}")
            if rec["format"] == "legacy-generate-cuts-1":
                found[path.parent.name] = path.parts[-5]
                self.assertEqual(wrappers.compose(rec["format"], rec["body"]).encode(), data)
                self.assertEqual(hashlib.sha256(wrappers.compose(rec["format"], rec["body"]).encode()).hexdigest(),
                                 path.parent.name)
                self.assertEqual(coordinator.recovered_body(data.decode()), rec["source"])
                changed = bytearray(data)
                changed[len(wrappers.LEGACY_CUT_HOOK) + 10] ^= 1  # one byte of the body
                self.assertEqual(wrappers.recognize(bytes(changed), sha256=path.parent.name)["outcome"], "mismatch")
        self.assertEqual(found, TEN_LEGACY)


# Plan task 9: the two StockSim solvers whose answer was over 16 MiB under a spaced loader, and what their mechanical
# recomposition with the compact loader gives (full SHA-256). 14e906614129 was the published incumbent (fora-legacy-1,
# its recorded candidate); f3246e824cc7 the archived submission (legacy-generate-cuts-1, the recovered body).
STOCKSIM_RECOMPOSED = {
    "14e906614129880f8aeadf234f6b8dc32f51d7a7dfbdc0dc145cf74feeeaa738":
        ("9ac89cd0acfb1725b428c1ba7e48ca57be0df6d82795ea4519209198c8d78611", "fora-legacy-1", "recorded candidate"),
    "f3246e824cc76e873535835c51711829461042a1ee7837f66d6b6ee5d38a0b01":
        ("6fba55fb0641ca2ca8215b5c0386376cc62edd241c4d8159bfb68d48c5e18e84", "legacy-generate-cuts-1",
         "recovered body"),
}


STOCKSIM_14 = "14e906614129880f8aeadf234f6b8dc32f51d7a7dfbdc0dc145cf74feeeaa738"
STOCKSIM_F3 = "f3246e824cc76e873535835c51711829461042a1ee7837f66d6b6ee5d38a0b01"
STOCKSIM_UNKNOWN = "013e294bbeb17aa1a9a1fbd170235f5702fbfe56b37be1e5282d994dd94c1587"  # submission 1: authors unknown


def copy_key(test: unittest.TestCase, slug: str) -> Path:
    """A writable COPY of the live registry's folders of `slug` under a temporary root (the regression inputs and
    witnesses left out: their index is kept), for FORA_REGISTRY inside this process only. Returns the copy's root."""
    tmp = Path(tempfile.mkdtemp(prefix="fora-live-copy-"))
    test.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
    copy = tmp / "registry"

    def skip(folder, names):
        return [n for n in names if Path(folder).name == "regression" and n.startswith("reg-")] + \
            [n for n in names if n.startswith("exposure")]

    shutil.copytree(LIVE_REGISTRY / slug, copy / slug, ignore=skip)
    for path in copy.rglob("*"):  # records are made read-only; the copy must be writable to record
        path.chmod(path.stat().st_mode | 0o200)
    return copy


@unittest.skipUnless((LIVE_REGISTRY / "stocksim2026").is_dir(), "the live registry snapshot is not beside this worktree")
class LiveStockSimRecomposition(unittest.TestCase):
    """On a COPY of the live StockSim key: both affected archives recompose to the expected new bytes, each re-derived
    exactly from the original's stored bytes; the originals stay immutable and suspended."""

    def test_both_archives_recompose_exactly_and_the_originals_stay_as_they_were(self):
        copy = copy_key(self, "stocksim2026")
        registry_as_of(copy)  # the live key holds both recompositions since
        with mock.patch.dict(os.environ, {registry.ENV_VAR: str(copy)}):
            settings = config.load()
            self.assertEqual(registry.location(settings), copy)
            key = registry.keys(settings, "stocksim2026")[0]
            view0 = registry.view(settings, key)
            originals = {s: tree(registry.record_dir(settings, key, s)) for s in STOCKSIM_RECOMPOSED}
            rows = {r["sha256"]: r for r in registry.requalify_loader(settings, key, dry_run=True)}
            for old, (new, form, source) in STOCKSIM_RECOMPOSED.items():
                self.assertEqual((rows[old]["outcome"], rows[old]["new_sha256"], rows[old]["source"]),
                                 ("would record", new, source), rows[old]["why"])
            rows = {r["sha256"]: r for r in registry.requalify_loader(settings, key, actor="test")}
            for old, (new, form, source) in STOCKSIM_RECOMPOSED.items():
                self.assertEqual(rows[old]["outcome"], "recorded", rows[old]["why"])
                data = registry.solver_bytes(settings, key, old)
                found = wrappers.recognize(data, sha256=old)
                self.assertEqual(found["format"], form)
                self.assertEqual(wrappers.compose(form, found["body"]).encode(), data)  # the original, byte for byte
                stored = registry.solver_bytes(settings, key, new)
                self.assertEqual(hashlib.sha256(stored).hexdigest(), new)
                footer = wrappers.BY_NAME[form].footer
                kept = data.decode()[:-len(footer)]
                head = "" if form.startswith("fora-") else engine.DEFAULT_HOOKS
                self.assertEqual(stored.decode(), head + kept + ("" if head == "" else "\n") + engine.LOADER)
                check = registry.verify_recomposition(settings, key, new)
                self.assertTrue(check["ok"], check["why"])
                self.assertEqual(check["source"], source)
                self.assertIn(new, registry.view(settings, key)["awaiting"])
                after = tree(registry.record_dir(settings, key, old))
                self.assertEqual({k: v for k, v in after.items() if not k.startswith("attachments")},
                                 {k: v for k, v in originals[old].items() if not k.startswith("attachments")})
            again = {r["sha256"]: r for r in registry.requalify_loader(settings, key, actor="test")}
            self.assertEqual({again[old]["outcome"] for old in STOCKSIM_RECOMPOSED}, {"already recorded"})
            view = registry.view(settings, key)
            self.assertEqual(view["suspended"], view0["suspended"])  # never un-suspended
            self.assertEqual((view["generation"], view["token"], view["eligible"], view["incumbent"]),
                             (view0["generation"], view0["token"], view0["eligible"], view0["incumbent"]))
            # the rotation alone put the repaired release fifth; the plan gives it its predeclared slot (task 9)
            from fora import paired

            new14 = STOCKSIM_RECOMPOSED[STOCKSIM_14][0]
            listed = [sha for sha, _ in registry.contenders(settings, key, awaiting=True)]
            alone = paired.rotation_order(paired.deferred_record(settings, key), listed)
            self.assertEqual(alone.index(new14), 4)
            plan = paired.historical_plan(settings, key, alone, paired.deferred_record(settings, key), settings.paired)
            self.assertEqual(plan["priority"], [new14])
            self.assertEqual(plan["reservable"][0], new14)
            self.assertEqual(plan["routes"][STOCKSIM_RECOMPOSED[STOCKSIM_F3][0]]["route"], "awaiting")  # rotates
            self.assertEqual(plan["routes"][STOCKSIM_UNKNOWN]["route"], "diagnostic-only")  # never a reserved slot
            self.assertNotIn(STOCKSIM_UNKNOWN, plan["reservable"])
            self.assertEqual(plan["repaired"][new14]["original"], STOCKSIM_14)


class Registry:
    """One key of a temporary registry with helpers to record solvers and their failures."""

    def __init__(self, test: unittest.TestCase):
        os.environ.pop(registry.ENV_VAR, None)
        self.root = Path(tempfile.mkdtemp(prefix="fora-requalify-"))
        test.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.settings = settings_at(self.root)
        self.problem = toy_problem()
        self.key = registry.key_of(self.problem, self.settings)
        self.folder = registry.home(self.settings, self.key)

    def solver(self, tag: str, *, loader: str = "legacy-2", editable: bool = True, authors=(OPUS,)) -> str:
        """A released fora solver composed with `loader`, its candidate and formulation kept as its editable parent and
        a review binding naming its authors."""
        cand = Candidate(solver=tagged(tag), origin="A2", method="m1")
        text = engine.compose(cand.solver, None, loader=loader)
        seed = self.root / "seed" / tag
        seed.mkdir(parents=True, exist_ok=True)
        parent = {}
        if editable:
            (seed / "candidate.json").write_text(json.dumps(cand.to_dict()))
            (seed / "formulation.json").write_text(json.dumps(formulation().to_dict()))
            parent = {"candidate.json": seed / "candidate.json", "formulation.json": seed / "formulation.json"}
        reviews = []
        if authors:
            (seed / "C2-1.json").write_text(json.dumps({"checkpoint": "C2", "decision": PASS, "subject": cand.id}))
            (seed / "C2-1.binding.json").write_text(json.dumps({
                "checkpoint": "C2", "decision": PASS, "subject": cand.id, "author": "A2",
                "author_models_used": list(authors), "reviewer_models_used": [ASTRA]}))
            reviews = [seed / "C2-1.json"]
        registry.save_record(self.settings, self.key, text.encode(), parent=parent, reviews=reviews,
                             info={"origin": "A2", "candidate": cand.id, "run": "old/run", "method": "m1"})
        return releases.sha256(text)

    def case(self, tag: str, **expected) -> Case:
        data = json.loads(Path(self.problem.public[-1].path).read_text())
        data["capacity"] += 1 + int(hashlib.sha256(tag.encode()).hexdigest()[:6], 16)
        path = self.root / "cases" / f"{tag}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return Case(f"adv-{tag}", str(path), 5, REGRESSION, expected={"feasible": True, **expected})

    def fail(self, sha_: str, case: Case, status: str | None, *, suspend: bool = True) -> None:
        """A confirmed failure of `sha_` on `case`; `status`: the captured failure detail's status (None: no detail)."""
        item = case.to_dict()
        if status:
            item["failure"] = {"status": status, "output": {"bytes": 20709117 if status == TOO_LARGE else 10,
                                                            "over_limit": status == TOO_LARGE}}
        if suspend:
            registry.suspend(self.settings, self.key, sha_, why=f"failed {case.name}: {status}", witnesses=[item],
                             actor="test")
        else:
            registry.add_regressions(self.settings, self.key, [item], failed_by=sha_, why=f"failed: {status}",
                                     actor="test")


class RequalifyLoaderTests(unittest.TestCase):
    def setUp(self):
        r = self.r = Registry(self)
        self.big = r.solver("big")  # suspended: its answer was over the size limit
        r.fail(self.big, r.case("big"), TOO_LARGE)
        self.wrong = r.solver("wrong")  # suspended for an infeasible answer: not a loader matter
        r.fail(self.wrong, r.case("wrong"), "infeasible")
        archived = "import json\n\ndef solve(instance, t):\n    return {}\n\nprint(json.dumps(solve({}, 1)))\n"
        registry.import_candidate(r.settings, r.key, archived.encode(), provenance={"source": "an old archive"})
        self.foreign = releases.sha256(archived)  # not a fora composition: nothing to recompose
        r.fail(self.foreign, r.case("big"), None)  # the same input, no detail of its own and no class on the case
        self.compact = r.solver("compact", loader="current")  # already compact: serialization cannot be the cause
        r.fail(self.compact, r.case("compact"), TOO_LARGE)
        # a legacy-1 release without editable source, with a recorded (not suspending) failure: body recovered
        self.bare = r.solver("bare", loader="legacy-1", editable=False)
        r.fail(self.bare, r.case("bare"), TOO_LARGE, suspend=False)

    def rows(self, **kw) -> dict[str, dict]:
        return {row["sha256"]: row for row in registry.requalify_loader(self.r.settings, self.r.key, **kw)}

    def test_the_dry_run_lists_what_would_be_recorded_and_writes_nothing(self):
        r = self.r
        before = tree(registry.location(r.settings))
        rows = self.rows(dry_run=True)
        self.assertEqual(tree(registry.location(r.settings)), before)  # not one byte, not one new file
        self.assertEqual({s: row["outcome"] for s, row in rows.items()},
                         {self.big: "would record", self.compact: "current loader", self.bare: "would record"})
        self.assertNotIn(self.wrong, rows)  # an infeasible answer is not a size failure
        self.assertNotIn(self.foreign, rows)  # its failure carries no class (no detail, attachment or case class)
        big = rows[self.big]
        self.assertEqual((big["status"], big["loader_from"], big["source"]), ("suspended", "legacy-2",
                                                                              "recorded candidate"))
        self.assertEqual([(e["class"], e["source"]) for e in big["evidence"]], [(TOO_LARGE, "detail")])
        self.assertEqual(big["authorship"]["models"], [OPUS])  # inherited: the independent reviewer can be chosen
        self.assertEqual(big["new_sha256"], releases.sha256(engine.compose(tagged("big"))))
        bare = rows[self.bare]
        self.assertEqual((bare["status"], bare["loader_from"], bare["source"]), ("recorded", "legacy-1",
                                                                                 "recovered body"))
        self.assertEqual(bare["new_sha256"], releases.sha256(engine.compose(tagged("bare"))))

    def test_new_bytes_await_qualification_and_the_original_is_untouched(self):
        r = self.r
        view0 = registry.view(r.settings, r.key)
        failures0 = registry.failures(r.settings, r.key, self.big)
        rows = self.rows(actor="test-requalify")
        new = rows[self.big]["new_sha256"]
        self.assertEqual(rows[self.big]["outcome"], "recorded")
        text = registry.solver_bytes(r.settings, r.key, new).decode()
        old = registry.solver_bytes(r.settings, r.key, self.big).decode()
        self.assertEqual(text, engine.compose(tagged("big")))  # the current (compact) loader
        self.assertEqual(engine.loader_of(text), "current")
        self.assertEqual(text[:-len(engine.LOADER)], old[:-len(engine.LEGACY_LOADERS["legacy-2"])])  # only the loader
        # provenance: recomposed from <sha> with loader <name>, why; authorship inherited; editable source kept
        entry = registry.record(r.settings, r.key, new)
        info = entry["info"]
        self.assertEqual((info["recomposed_from"], info["loader"], info["loader_from"]),
                         (self.big, engine.LOADER_VERSION, "legacy-2"))
        self.assertIn("16,777,216-byte limit", info["why"])
        self.assertEqual((info["authorship"]["status"], info["authorship"]["models"]), ("known", [OPUS]))
        self.assertEqual(entry["reviews"], [])  # the new bytes were never reviewed: a comparison and C5 review them
        self.assertEqual(sorted(entry["parent"]), ["candidate.json", "formulation.json"])
        cand = Candidate.from_dict(json.loads((registry.record_dir(r.settings, r.key, new) / "parent" /
                                               "candidate.json").read_text()))
        self.assertEqual(releases.sha256(engine.compose(cand.solver, cand.strengthening)), new)
        evidence = json.loads((registry.record_dir(r.settings, r.key, new) / "evidence" /
                               registry.RECOMPOSED).read_text())
        self.assertEqual((evidence["recomposed_from"], evidence["identical_before_loader"]), (self.big, True))
        # awaiting qualification only: never eligible, qualified or the incumbent through recomposition
        view = registry.view(r.settings, r.key)
        self.assertIn(new, view["awaiting"])
        self.assertNotIn(new, view["eligible"] + view["qualified"] + [view["incumbent"]])
        candidate = registry._candidates(r.folder)[new]
        self.assertEqual((candidate["status"], candidate["recomposed_from"]), ("awaiting", self.big))
        with self.assertRaises(registry.Refused):
            registry.add_eligible(r.settings, r.key, new, why="by hand")
        with self.assertRaises(registry.Refused):
            registry.publish(r.settings, r.key, new, expected=view["token"], why="by hand")
        with self.assertRaises(registry.Refused):  # qualification needs a passing recheck of these bytes
            registry.qualify(r.settings, r.key, new, recheck={}, why="by hand")
        # the original stays exactly as it was: suspended, with its failures; the token did not move
        self.assertEqual(view["suspended"], view0["suspended"])
        self.assertEqual((view["generation"], view["token"]), (view0["generation"], view0["token"]))
        self.assertEqual(registry.failures(r.settings, r.key, self.big), failures0)
        self.assertEqual(registry.record(r.settings, r.key, self.big)["info"]["candidate"], cand.id)
        attached = sorted((registry.record_dir(r.settings, r.key, self.big) / "attachments").glob("*-recomposed.json"))
        self.assertEqual(json.loads(attached[-1].read_text())["sha256"], new)
        event = [e for e in registry.history(r.settings, r.key) if e.get("sha") == new and e["action"] == "awaiting"]
        self.assertEqual((event[0]["recomposed_from"], event[0]["actor"]), (self.big, "test-requalify"))
        # the rotation offers it to a comparison; a comparison never runs it before it qualifies
        self.assertIn(new, dict(registry.contenders(r.settings, r.key, awaiting=True)))
        self.assertNotIn(new, dict(registry.contenders(r.settings, r.key)))
        offered = {h["sha256"]: h for h in coordinator.archived_versions(r.settings, r.key, set())}
        self.assertEqual(offered[new]["authors"]["models"], [OPUS])
        self.assertNotIn("excluded", offered[new])
        # the mechanically recovered legacy-1 body is recorded too, its candidate built from that body
        bare = rows[self.bare]["new_sha256"]
        self.assertEqual(registry.solver_bytes(r.settings, r.key, bare).decode(), engine.compose(tagged("bare")))
        self.assertIn(bare, registry.view(r.settings, r.key)["awaiting"])

    def test_it_is_idempotent_and_a_suspended_recomposition_is_never_offered_again(self):
        r = self.r
        new = self.rows()[self.big]["new_sha256"]
        before = tree(registry.location(r.settings))
        again = self.rows()
        self.assertEqual(again[self.big]["outcome"], "already recorded")
        self.assertEqual(again[self.big]["new_status"], "awaiting")
        self.assertEqual(tree(registry.location(r.settings)), before)
        registry.suspend(r.settings, r.key, new, why="failed in a comparison", actor="test")  # its own verdict
        third = self.rows()
        self.assertEqual((third[self.big]["outcome"], third[self.big]["new_status"]), ("already recorded", "suspended"))
        self.assertEqual(registry._candidates(r.folder)[new]["status"], "suspended")
        self.assertIn(new, registry.view(r.settings, r.key)["suspended"])
        self.assertNotIn(new, dict(registry.contenders(r.settings, r.key, awaiting=True)))

    def test_failure_evidence_reads_the_detail_an_attachment_or_the_case_class(self):
        r = self.r
        replayed = r.solver("replayed")
        case = r.case("replayed")
        r.fail(replayed, case, None)
        row = next(x for x in registry.regression_rows(r.settings, r.key) if x["source"] == case.name)
        registry.attach(r.settings, r.key, replayed, "replay", {"rows": [{"case": row["name"], "status": TOO_LARGE}]})
        classed = r.solver("classed")
        r.fail(classed, r.case("classed", **{"class": TOO_LARGE}), None)  # A6's defeat class on the case
        self.assertEqual([(e["class"], e["source"]) for e in registry.failure_evidence(r.settings, r.key, self.big)],
                         [(TOO_LARGE, "detail")])
        found = registry.failure_evidence(r.settings, r.key, replayed)
        self.assertEqual(found[0]["class"], TOO_LARGE)
        self.assertTrue(found[0]["source"].startswith("attachment ") and found[0]["source"].endswith("-replay.json"))
        self.assertEqual([(e["class"], e["source"]) for e in registry.failure_evidence(r.settings, r.key, classed)],
                         [(TOO_LARGE, "case")])
        self.assertEqual([e["class"] for e in registry.failure_evidence(r.settings, r.key, self.foreign)], [None])
        rows = self.rows(dry_run=True)
        self.assertEqual((rows[replayed]["outcome"], rows[classed]["outcome"]), ("would record", "would record"))

    def test_the_command_line_dry_run_writes_nothing(self):
        r = self.r
        before = tree(registry.location(r.settings))
        out = io.StringIO()
        with mock.patch.object(config, "load", return_value=r.settings), contextlib.redirect_stdout(out):
            registry.main(["--data", str(FIXTURES), "requalify-loader", "toyknap", "--dry-run"])
        rows = {row["sha256"]: row for row in json.loads(out.getvalue())}
        self.assertEqual(rows[self.big]["outcome"], "would record")
        self.assertEqual(tree(registry.location(r.settings)), before)
        out = io.StringIO()
        with mock.patch.object(config, "load", return_value=r.settings), contextlib.redirect_stdout(out):
            registry.main(["--data", str(FIXTURES), "requalify-loader", "toyknap"])
        rows = {row["sha256"]: row for row in json.loads(out.getvalue())}
        self.assertEqual(rows[self.big]["outcome"], "recorded")
        self.assertIn(rows[self.big]["new_sha256"], registry.view(r.settings, r.key)["awaiting"])

    def test_the_pin_step_can_be_turned_off_and_never_stops_a_pin(self):
        r = self.r
        r.settings.extra["paired"] = dict(r.settings.paired, requalify_loader=False)  # fora.toml [paired]
        self.assertEqual(registry.requalify_at_pin(r.settings, r.key, actor="t", log=lambda m: None), [])
        self.assertEqual(registry.view(r.settings, r.key)["awaiting"], [])  # nothing recomposed
        r.settings.extra["paired"] = dict(r.settings.paired, requalify_loader=True)
        with mock.patch.object(registry, "requalify_loader", side_effect=OSError("disk")):
            rows = registry.requalify_at_pin(r.settings, r.key, actor="t", log=lambda m: None)
        self.assertEqual(rows[0]["outcome"], "error")


class PairedRequalificationTests(unittest.TestCase):
    """The whole path on the paired fixture: a suspended solver whose answer was over the size limit is recomposed
    at the pin, qualified only by the common comparison, and published only after C5 with the model opposite its
    authors approving it; the original stays suspended."""

    def test_a_too_large_solver_is_recomposed_qualified_by_the_comparison_and_released_after_c5(self):
        h = Paired(self)
        key = registry.key_of(h.problem, h.base)
        big = h.seed_incumbent("big", loader="legacy-2")  # authors: OPUS (its kept review binding)
        case = Case("adv-big", h.variant("adv-big"), 5, REGRESSION, expected=h.witnessed("adv-big"))
        registry.suspend(h.base, key, big, why="answer over the 16 MiB limit", actor="test", witnesses=[
            case.to_dict() | {"failure": {"status": TOO_LARGE, "output": {"bytes": 20709117, "over_limit": True}}}])
        inc = h.seed_incumbent("inc")  # the eligible incumbent, composed with the current loader
        regression = {c.name for c in registry.regression_cases(h.base, key)}
        fake = engine.evaluate  # the fixture's fake engine; a spaced answer is too large on the regression case

        def evaluate(source, cases, **kw):
            report = fake(source, cases, **kw)
            if SPACED_DUMP in source:
                for r in report.results:
                    if r.case in regression:
                        r.status, r.objective, r.message = TOO_LARGE, None, "over the 16 MiB limit"
            return report

        h.values = {"big": 12.0}  # the best contender once it can answer
        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            record = h.run()
        pinned = [r for r in h.pin["requalified"] if r["sha256"] == big]
        self.assertEqual(pinned[0]["outcome"], "recorded")
        new = pinned[0]["new_sha256"]
        name = f"arch/{new[:12]}"
        self.assertEqual(record["contenders"].count(name), 1)  # through the rotation, once
        self.assertEqual(row_of(record, new)["outcome"], "qualified", row_of(record, new)["why"])
        self.assertEqual((record["outcome"]["winner"], record["decision"]["released"]), (name, name))
        approved = bindings(h.run_dir / "final" / "historical" / new[:12], a5.APPROVAL)[0]
        self.assertEqual((approved["decision"], approved["author_models_used"], approved["reviewer_models_used"]),
                         (PASS, [OPUS], [ASTRA]))  # the model opposite the inherited authors
        self.assertEqual(approved["artifact_sha256"], new)
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], new)  # a comparison win and C5 published it
        self.assertIn(big, view["suspended"])  # never un-suspended
        self.assertNotIn(big, view["eligible"])
        self.assertEqual(engine.loader_of(registry.solver_bytes(h.base, key, new).decode()), "current")
        actions = [(e["action"], e.get("sha")) for e in registry.history(h.base, key)]
        self.assertIn(("qualified", new), actions)
        self.assertNotEqual(inc, view["incumbent"])


    def test_both_recomposed_kinds_face_every_check_before_a_winner_reaches_independent_release(self):
        """Plan task 9 acceptance: a repaired prior release (fora-legacy-2, its recorded candidate) and an archived
        legacy-generate-cuts-1 submission, both over the size limit under spaced loaders. Each recomposition passes
        its exact-byte check, the required regression replay and the fresh suites in ONE comparison with the
        unchanged eligible control; the repaired release is planned in its predeclared slot; only the winner's C5
        with the opposite-model approval publishes it; both originals stay suspended."""
        h = Paired(self)
        key = registry.key_of(h.problem, h.base)
        too_large = {"failure": {"status": TOO_LARGE, "output": {"bytes": 20709117, "over_limit": True}}}
        case = Case("adv-big", h.variant("adv-big"), 5, REGRESSION, expected=h.witnessed("adv-big"))
        big = h.seed_incumbent("big", loader="legacy-2")  # a release; authors: OPUS (its kept review binding)
        registry.suspend(h.base, key, big, why="answer over the 16 MiB limit", actor="test",
                         witnesses=[case.to_dict() | too_large])
        old = legacy(tagged("old").rstrip())
        registry.import_candidate(h.base, key, old.encode(), provenance={
            "source": "submission 2", "authorship": registry._authorship([ASTRA], ["its call records"])})
        registry.suspend(h.base, key, sha(old), why="answer over the 16 MiB limit", actor="test",
                         witnesses=[case.to_dict() | too_large])
        h.seed_incumbent("inc")  # the unchanged eligible control, composed with the current loader
        view0 = registry.view(h.base, key)
        regression = {c.name for c in registry.regression_cases(h.base, key)}
        fake = engine.evaluate  # the fixture's fake engine; a spaced loader's answer is too large on the regression

        def evaluate(source, cases, **kw):
            report = fake(source, cases, **kw)
            if 'separators=(",", ":")' not in source:
                for r in report.results:
                    if r.case in regression:
                        r.status, r.objective, r.message = TOO_LARGE, None, "over the 16 MiB limit"
            return report

        h.values = {"big": 12.0, "old": 11.0}
        with mock.patch.object(engine, "evaluate", side_effect=evaluate):
            record = h.run()
        made = {r["sha256"]: r["new_sha256"] for r in h.pin["requalified"] if r.get("outcome") == "recorded"}
        repaired, archived = made[big], made[sha(old)]
        budget = json.loads((h.run_dir / "budget.json").read_text())
        self.assertEqual(budget["plan"]["repaired"]["hashes"], [repaired])  # predeclared before the rotation's slot
        self.assertEqual(budget["contenders"]["historical_hashes"][0], repaired)
        self.assertIn("control", record["contenders"])  # the unchanged eligible control in the same comparison
        for new in (repaired, archived):
            name = f"arch/{new[:12]}"
            self.assertEqual(record["contenders"].count(name), 1)
            row = next(r for r in record["historical"] if r.get("name") == name and "exact" in r)
            self.assertTrue(row["exact"]["ok"], row["exact"])  # exact bytes, checked before it was measured
            verdict = record["head_to_head"][record["contenders"].index(name)]
            self.assertEqual(verdict["blockers"], [], verdict)  # the required regression replay among the gates
            self.assertIsNotNone(verdict["Q"])  # measured on the fresh suites
            self.assertEqual(row_of(record, new)["outcome"], "qualified", row_of(record, new)["why"])
        winner = f"arch/{repaired[:12]}"
        self.assertEqual((record["outcome"]["winner"], record["decision"]["released"]), (winner, winner))
        approved = bindings(h.run_dir / "final" / "historical" / repaired[:12], a5.APPROVAL)[0]
        self.assertEqual((approved["decision"], approved["author_models_used"], approved["reviewer_models_used"],
                          approved["artifact_sha256"]), (PASS, [OPUS], [ASTRA], repaired))
        view = registry.view(h.base, key)
        self.assertEqual(view["incumbent"], repaired)  # only the win and C5 with the independent approval publish it
        self.assertIn(archived, view["qualified"])
        self.assertNotIn(archived, view["eligible"])  # qualified by the comparison, never eligible by recomposition
        self.assertEqual(set(view["suspended"]) & {big, sha(old)}, {big, sha(old)})  # the originals stay suspended
        self.assertEqual(set(view0["suspended"]) - set(view["suspended"]), set())


if __name__ == "__main__":
    unittest.main()
