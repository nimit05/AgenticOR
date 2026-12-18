"""Exercise the pinned FrontierOR toolkit offline using its native test runner."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from frontieror.cli import _load_entry
from frontieror.config import Project, load_project
from frontieror.data import Image, Instance, Problem
from frontieror.environment import AlgorithmEnv
from frontieror.testing import Runner
from frontieror.tools import Tools

from evaluator import check, instance
from policy import Rejected

SCHEMA = {
    "type": "object",
    "required": ["objective_value", "tour", "edges", "visited_nodes"],
    "properties": {
        "objective_value": {"type": "number"},
        "tour": {"type": "array", "items": {"type": "integer"}},
        "visited_nodes": {"type": "array", "items": {"type": "integer"}},
        "edges": {
            "type": "array",
            "items": {
                "type": "array",
                "minItems": 2,
                "maxItems": 2,
                "items": {"type": "integer"},
            },
        },
    },
}


class HarnessTest(unittest.TestCase):
    def test_pipeline(self):
        config = load_project()
        entry = _load_entry(config, config.agent["entry"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = Project(root, [], {})
            samples = []
            for seed in (2000, 2004, 2013):
                path = root / f"local-{seed}.json"
                path.write_text(json.dumps(instance(seed)))
                samples.append(Instance(path.stem, path, 5))
            problem = Problem(
                "fischetti1998",
                "Synthetic OP",
                "maximize",
                "",
                "{}",
                "{}",
                json.dumps(SCHEMA),
                samples,
            )
            image = Image("python-3.14", "3.14", None, [], "", 50, 10240)
            env = AlgorithmEnv(
                Path(sys.prefix), Path(sys.executable), root / "requirements.lock"
            )
            runner = Runner(project, image, env=env)
            tools = Tools(project, problem, runner)
            with self.assertRaisesRegex(Rejected, "docker"):
                entry(problem, tools, {"iterations": 8})
            self.assertFalse(tools.algorithm_folder.exists())
            # Exercise only the trusted offline fixture under the native runner.
            code = Path(__file__).with_name("solve.py").read_text()
            self.assertTrue(tools.test(code, add_data_loader=False).passed)
            tools.save(code, add_data_loader=False)
            for sample in samples:
                result = runner.run(
                    tools.algorithm_folder,
                    problem,
                    sample,
                    root / "saved" / sample.name,
                )
                self.assertTrue(result.ok, result.message)
                check(
                    json.loads(sample.path.read_text()),
                    json.loads(result.solution.read_text()),
                )
            bad = tools.test(
                "def solve(instance, time_limit_s): return {}",
                instances=[samples[0].name],
            )
            self.assertFalse(bad.passed)


if __name__ == "__main__":
    unittest.main()
