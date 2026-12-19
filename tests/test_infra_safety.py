"""fora.safety: the static filter on generated code (offline)."""

import subprocess
import textwrap
import unittest
from pathlib import Path

from fora import safety

ROOT = Path(__file__).resolve().parent.parent

GOOD = '''
"""A solver. Unlike Gurobi-based codes, this one uses HiGHS."""
from __future__ import annotations
import json, math, time, random, heapq, threading, itertools, collections, warnings, traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from re import compile
import numpy as np
from scipy.optimize import milp
import highspy


@dataclass(order=True)
class Item:
    weight: int
    tags: list = field(default_factory=list)

    def __lt__(self, other):
        return self.weight < other.weight


class Pool:
    def __init__(self):
        self.best = None

    def __repr__(self):
        return f"{self.__class__.__name__}({self.__dict__})"


def solve(instance, time_limit_s, seed=0):
    deadline = time.monotonic() + time_limit_s - max(3, 0.15 * time_limit_s)
    pattern = compile("x+")
    rng = np.random.default_rng(seed)
    text = json.dumps({"a": 1})
    return {"objective_value": 0.0}
'''


def rejected(code: str, **kw) -> str:
    try:
        safety.check(code, **kw)
    except safety.Unsafe as error:
        return str(error)
    raise AssertionError(f"accepted:\n{code}")


def solver(body: str = "    return {'objective_value': 0}", header: str = "") -> str:
    return textwrap.dedent(header) + "\ndef solve(instance, time_limit_s):\n" + body + "\n"


class Accepts(unittest.TestCase):
    def test_ordinary_solver(self):
        safety.check(GOOD)

    def test_entries_and_arity(self):
        safety.check("def separate(instance, point, round_index):\n    return []\n", entry="separate", arity=3)
        safety.check("import random\ndef generate(seed, scale):\n    return {}\n", entry="generate", arity=2)
        safety.check("def solve(*args):\n    return {}\n")
        safety.check("def solve(instance, limit=10, *, verbose=False):\n    return {}\n")

    def test_shadowed_builtin_and_stdlib(self):
        safety.check(solver("    def input(x):\n        return x\n    return input({})"))
        safety.check(solver("    return {}", header="import csv, statistics, fractions, decimal, queue, ast, zlib\n"))

    def test_imports(self):
        names = safety.imports(GOOD)
        self.assertEqual(names, {"__future__", "json", "math", "time", "random", "heapq", "threading", "itertools",
                                 "collections", "warnings", "traceback", "concurrent", "dataclasses", "re", "numpy",
                                 "scipy", "highspy"})
        self.assertEqual(safety.imports("from . import x\nimport os.path as p\n"), {"os"})


class Rejects(unittest.TestCase):
    def test_denied_modules_with_line_and_fix(self):
        for module in ("os", "sys", "subprocess", "socket", "pickle", "importlib", "io", "pathlib", "argparse",
                       "multiprocessing", "shutil", "tempfile", "ctypes", "logging", "asyncio", "urllib.request"):
            message = rejected(solver(header=f"import math\nimport {module}\n"))
            self.assertIn(f"line 2: `{module}` is not allowed", message)
            self.assertIn("Fix:", message)

    def test_each_fix_is_spelled_out_once(self):
        message = rejected(solver(header="import os\nimport sys\n"))
        self.assertEqual(message.count("Fix:"), 1)
        self.assertIn("line 1: `os`", message)
        self.assertIn("line 2: `sys`", message)

    def test_dotted_and_from_imports(self):
        self.assertIn("`concurrent.interpreters` is not allowed", rejected(solver(header="from concurrent import interpreters\n")))
        self.assertIn("`scipy.io` is not allowed", rejected(solver(header="from scipy import io\n")))
        self.assertIn("`scipy.io` is not allowed", rejected(solver("    return scipy.io.loadmat('x')", header="import scipy\n")))
        self.assertIn("`os` is not allowed", rejected(solver(header="from os import path\n")))
        self.assertIn("private module", rejected(solver(header="import _thread\n")))
        self.assertIn("relative imports", rejected(solver(header="from . import helpers\n")))

    def test_unknown_and_commercial_packages(self):
        self.assertIn("`requests` is not installed", rejected(solver(header="import requests\n")))
        self.assertIn("commercial solver", rejected(solver(header="import gurobipy as gp\n")))
        self.assertIn("`gurobi`", rejected(solver("    return pulp.GUROBI_CMD()", header="import pulp\n")))
        self.assertIn("`cplex`", rejected(solver("    return SolverFactory('cplex')")))
        self.assertIn("`xpress`", rejected(solver("    return {'solver': 'XPRESS'}")))
        safety.check(solver("    return {'expression': 'complex simplex'}"))  # no false positives

    def test_highspy_with_ortools(self):
        message = rejected(solver(header="import highspy\nfrom ortools.sat.python import cp_model\n"))
        self.assertIn("line 2: imports both highspy and ortools", message)
        rejected(solver(header="import ortools\nimport highspy as hs\n"))
        safety.check(solver(header="from ortools.sat.python import cp_model\nfrom scipy.optimize import milp\n"))

    def test_banned_calls_and_internals(self):
        for call in ("open('x')", "eval('1')", "exec('x=1')", "compile('1', 'f', 'eval')", "__import__('os')",
                     "globals()", "locals()", "vars()", "input()", "breakpoint()", "exit(0)"):
            name = call.split("(")[0]
            self.assertIn(f"line 4: `{name}` is not allowed", rejected(solver(f"    x = 1\n    {call}\n    return {{}}")))
        self.assertIn("`.__subclasses__`", rejected(solver("    return ().__class__.__bases__[0].__subclasses__()")))
        self.assertIn("'__globals__'", rejected(solver("    return getattr(solve, '__globals__')")))
        self.assertIn("`__builtins__`", rejected(solver("    return __builtins__")))

    def test_file_methods(self):
        for body, name in (("df.to_csv('a.csv')", ".to_csv"), ("np.save('a', x)", "numpy.save"),
                           ("np.loadtxt('a')", ".loadtxt"), ("h.writeModel('m.mps')", ".writeModel"),
                           ("nx.write_gml(g, 'g')", "networkx.write_gml"), ("pd.read_json('f')", "pandas.read_json")):
            header = "import numpy as np\nimport networkx as nx\nimport pandas as pd\n"
            self.assertIn(name, rejected(solver(f"    {body}\n    return {{}}", header=header)))
        self.assertIn("numpy.save", rejected(solver(header="from numpy import save\n")))

    def test_main_block(self):
        self.assertIn("__main__", rejected(solver() + "\nif __name__ == '__main__':\n    solve({}, 1)\n"))

    def test_entry_problems(self):
        self.assertIn("no top-level function `solve`", rejected("def main(a, b):\n    return {}\n"))
        self.assertIn("no top-level function `solve`", rejected("class S:\n    def solve(self, a, b):\n        return {}\n"))
        self.assertIn("defined 2 times (lines 1, 3)", rejected("def solve(a, b):\n    return 1\ndef solve(a, b):\n    return 2\n"))
        self.assertIn("takes 1 positional parameters, not 2", rejected("def solve(instance):\n    return {}\n"))
        self.assertIn("takes 3 positional parameters, not 2", rejected("def solve(a, b, c):\n    return {}\n"))
        self.assertIn("async def", rejected("async def solve(a, b):\n    return {}\n"))
        self.assertIn("keyword-only parameter", rejected("def solve(a, b, *, c):\n    return {}\n"))
        self.assertIn("line 4: `solve` is reassigned", rejected(solver() + "solve = None\n"))
        self.assertIn("`def separate(instance, point, round_index)`",
                      rejected("def separate(instance, point):\n    return []\n", entry="separate", arity=3))
        self.assertIn("`def generate(seed, scale)`", rejected("def generate(seed):\n    return {}\n", entry="generate", arity=2))

    def test_reserved_hooks(self):
        self.assertIn("defines `separate`", rejected(solver() + "\ndef separate(instance, point, round_index):\n    return []\n"))
        module = "def separate(instance, point, round_index):\n    return []\n\ndef solve(instance, t):\n    return {}\n"
        self.assertIn("defines `solve`", rejected(module, entry="separate", arity=3))

    def test_unparsable_and_empty(self):
        message = rejected("def solve(a, b:\n    return {}\n")
        self.assertIn("does not parse. line 1", message)
        self.assertIn("is empty", rejected("   \n"))
        with self.assertRaises(safety.Unsafe):
            safety.imports("def (")

    def test_many_problems_are_capped(self):
        body = "\n".join(f"    eval('{i}')" for i in range(30)) + "\n    return {}"
        message = rejected(solver(body))
        self.assertIn("more; check the rest of the code", message)
        self.assertLessEqual(message.count("\n- "), safety.MAX_PROBLEMS + 1)


class Python312(unittest.TestCase):
    def test_imports_and_runs_under_the_evolve_interpreter(self):
        python = ROOT / ".venv-evolve" / "bin" / "python"
        if not python.exists():
            self.skipTest("no .venv-evolve")
        script = ("import fora.safety as s\n"
                  "s.check('import json\\ndef solve(instance, time_limit_s):\\n    return {}\\n')\n"
                  "try:\n    s.check('import os\\ndef solve(a, b):\\n    return {}\\n')\nexcept s.Unsafe:\n    print('ok')\n")
        done = subprocess.run([str(python), "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=30)
        self.assertEqual(done.stdout.strip(), "ok", done.stderr)


if __name__ == "__main__":
    unittest.main()
