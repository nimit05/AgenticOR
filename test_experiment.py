import argparse
import asyncio
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiment
from evaluator import check, distance, instance, optimum, parameters, ratios
from solve import solve


class ExperimentTests(unittest.TestCase):
    def test_dp_against_enumeration(self):
        d = instance(0)
        feasible = []
        for size in range(2, d['n']):
            for path in itertools.permutations(range(2, d['n']+1), size):
                tour = (1, *path, 1)
                if sum(distance(d,a,b) for a,b in itertools.pairwise(tour)) <= d['t0']:
                    feasible.append(sum(d['prizes'][str(c)] for c in path))
        self.assertEqual(optimum(d), max(feasible))

    def test_checker(self):
        d = instance(1)
        s = solve(d, 60)
        check(d, s)
        for patch in [dict(edges=[]), dict(visited_nodes=[]), dict(objective_value=-1),
                      dict(tour=[1,2,1]), dict(tour=[1,2,2,1])]:
            with self.assertRaises(ValueError):
                check(d, s | patch)
        with self.assertRaises(ValueError):
            check(d | dict(t0=0), s)

    def test_bounds(self):
        for val in ['3.1', '-1', 'float("inf")', '0.1 + 1']:
            with self.assertRaises(ValueError):
                parameters(f'POWER = {val}\nBIAS = 1')

    def test_seed(self):
        for score in ratios((1,1), 0):
            self.assertTrue(0 <= score <= 1)

    def test_export(self):
        # Reproduce the diagnostic in a fresh directory instead of executing a previous run.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for filename in ('solve.py', 'evaluator.py', 'seed.py'):
                (root/filename).write_bytes((experiment.ROOT/filename).read_bytes())
            with patch.object(experiment, 'ROOT', root):
                asyncio.run(experiment.run(argparse.Namespace(model=None, iterations=3)))
            pilot, = (root/'runs').glob('*/pilot.py')
            self.assertFalse(list(root.rglob('*.zip')))
            d = instance(1000)
            (root/'input.json').write_text(json.dumps(d))
            subprocess.run([sys.executable, '-I', str(pilot), '--problem', 'fischetti1998',
                            '--instance', 'input.json', '--output', 'out.json',
                            '--time-limit', '60'], cwd=td, timeout=5, check=True)
            result = json.loads((root/'out.json').read_text())
            check(d, result)
            params = json.loads((pilot.parent/'report.json').read_text())['winner']['params']
            self.assertEqual(result, solve(d, 60, *params))
