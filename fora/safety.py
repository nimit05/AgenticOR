"""Static checks on generated code before it runs. Standard library only (the OpenEvolve workers use it).
Owner: INFRA agent.

The official sandbox is the real boundary; this filter keeps generated code inside the Main-track rules
(no network, no file access, no process control, open-source packages only) without banning ordinary
Python (classes with __init__, json, dataclasses, threading are fine).
"""

ALLOWED_PACKAGES = frozenset({"numpy", "scipy", "pandas", "networkx", "ortools", "pulp", "highspy", "pyomo"})


class Unsafe(ValueError):
    """The code may not run. The message is model-facing: say exactly what to change."""


def check(code: str, *, entry: str = "solve", arity: int = 2) -> None:
    """Raise Unsafe unless `code` parses, defines exactly one top-level `entry` function taking `arity`
    positional parameters, imports only the standard library (minus process, network, file-system and
    introspection modules) and ALLOWED_PACKAGES, does not import both highspy and ortools (their pinned
    Linux wheels cannot load in one process in the official image), defines no `__main__` block, and calls
    none of: eval, exec, compile, __import__, open, input, breakpoint, globals, locals, vars; uses no
    __subclasses__/__globals__/__builtins__/__code__; no file methods (tofile, fromfile, savetxt, loadtxt,
    read_csv, to_csv, read_pickle, to_pickle, writeModel, readModel); no commercial solver backends by name
    (gurobi, cplex, mosek, xpress, knitro, copt, hexaly)."""
    raise NotImplementedError


def imports(code: str) -> set[str]:
    """Top-level package names the code imports."""
    raise NotImplementedError
