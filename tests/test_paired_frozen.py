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

from fora import config, coordinator, engine, paired, registry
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
                                               "key_id": registry.key_id(key)})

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

    def test_only_a_run_without_a_launch_digest_or_protocol_file_is_legacy(self):
        def legacy(run_dir):
            (run_dir / "protocol.json").unlink()
            rewrite_json(run_dir / "budget.json", lambda b: {k: v for k, v in b.items() if k != "protocol_digest"})

        h, record, ran = self.run_with(legacy)
        self.assertFalse(record["protocol"]["frozen"])
        self.assertFalse(record["protocol"]["held"])
        self.assertTrue(ran)

        def unrecorded(run_dir):  # a protocol file the launch record does not name cannot be authenticated
            rewrite_json(run_dir / "budget.json", lambda b: b | {"protocol_digest": None})

        h, record, ran = self.run_with(unrecorded)
        self.assert_held_unopened(h, record, ran, "launch record")


if __name__ == "__main__":
    unittest.main()
