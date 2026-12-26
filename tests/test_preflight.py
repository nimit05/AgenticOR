"""Offline launch rehearsal and its isolation from the shared registry."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fora import config, preflight, problem, registry
from tests.test_dry_build import LIVE_REGISTRY, live_available, live_state


class Preflight(unittest.TestCase):
    def test_package_paths_are_relocated(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, scratch = root / "source", root / "scratch"
            source.mkdir()
            packages = source / registry.PACKAGES
            before = json.dumps([{"manifest": str(root / "original.json")}])
            packages.write_text(before)
            copy = preflight.isolated_registry(source, scratch)
            path = json.loads((copy / registry.PACKAGES).read_text())[0]["manifest"]
            self.assertTrue(Path(path).is_relative_to(scratch))
            self.assertEqual(packages.read_text(), before)

    @patch.dict(os.environ, {"FORA_LLM_BASE": "http://127.0.0.1:8317/v1", "FORA_LLM_KEY": "test-key"})
    @patch("http.client.HTTPConnection")
    def test_route_check_rejects_unauthorized_or_missing_model(self, connection):
        client = connection.return_value
        response = client.getresponse.return_value
        response.status = 401
        with self.assertRaisesRegex(ValueError, "401"):
            preflight.check_models()
        response.status = 200
        response.read.return_value = b'{"data":[]}'
        with self.assertRaisesRegex(ValueError, "lacks"):
            preflight.check_models()
        models = config.paired_pair(config.load().paired).values()
        response.read.return_value = json.dumps({"data": [{"id": m} for m in models]})
        preflight.check_models()
        for call in client.request.call_args_list:
            self.assertEqual(call.args, ("GET", "/v1/models"))

    @unittest.skipUnless(live_available(), "needs the eight-problem registry and starter data")
    @patch.dict(os.environ, {"FORA_REGISTRY": str(LIVE_REGISTRY)})
    def test_full_profile_on_disposable_registry(self):
        before = live_state()
        result = preflight.check()
        self.assertEqual(live_state(), before)
        self.assertEqual(len(result["problems"]), 8)
        self.assertTrue(result["verified"])
        for row in result["problems"]:
            self.assertEqual(row["work"], "full")
            self.assertEqual(len(row["author_review"]), 2)
            self.assertFalse(row["independent"])
            if row["designation"]:
                settings = config.load()
                p = problem.load(settings.data_dir / "problems" / row["slug"])
                authors = registry.authorship(settings, registry.key_of(p, settings), row["designation"])
                self.assertEqual(len(row["repair_tracks"]), int(len(authors["families"]) == 1))
        independent = preflight.check(team=True)
        self.assertTrue(independent["verified"])
        for row in independent["problems"]:
            self.assertTrue(row["independent"])
            self.assertEqual(row["repair_tracks"], [])
        with self.assertRaisesRegex(ValueError, "full work reservation"):
            preflight.check(minutes=10)
        self.assertEqual(live_state(), before)
