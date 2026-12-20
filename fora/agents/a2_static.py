"""Static facts about generated solver code (A2). Standard library only. Owner: A1A2 agent.

Detects the MIP extension of the solver contract (VARIABLES, export_model, to_variables, a call to
separate()), the evolve-block markers, the time budget's clock (contract point 3: a module-level monotonic
timestamp taken before any third-party import, used by the code) and the other contract points that a successful
run cannot show.
"""

from __future__ import annotations

import ast
import sys
from dataclasses import dataclass, field

START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"
MIP_MODULES = ("highspy", "pulp", "pyomo", "ortools.linear_solver", "ortools.math_opt")
MIP_NAMES = ("milp", "linprog")
CLOCKS = ("monotonic", "perf_counter", "monotonic_ns", "perf_counter_ns")  # clocks that never jump


@dataclass
class Facts:
    defines: set[str] = field(default_factory=set)  # top-level functions and classes
    assigns: set[str] = field(default_factory=set)  # top-level assigned names
    calls_separate: bool = False
    mip_api: bool = False  # builds an LP/MIP with an in-process solver API
    blocks: int = 0  # well-formed evolve blocks
    block_error: str = ""
    start_clock: str = ""  # module-level name holding a monotonic timestamp (contract point 3), "" when none
    clock_late: bool = False  # ... but taken after a third-party import (heavy imports escape the clock)
    clock_used: bool = False  # the name is read inside a function (the deadline is computed from it)

    @property
    def names(self) -> set[str]:
        return self.defines | self.assigns

    @property
    def exports_model(self) -> bool:
        return "VARIABLES" in self.assigns and {"export_model", "to_variables"} <= self.defines and self.calls_separate

    def missing_exports(self) -> list[str]:
        missing = [n for n in ("VARIABLES",) if n not in self.assigns]
        missing += [f"{n}()" for n in ("export_model", "to_variables") if n not in self.defines]
        if not self.calls_separate:
            missing.append("a root cutting-plane loop calling separate(instance, point, r)")
        return missing


def _targets(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        return [n for e in node.elts for n in _targets(e)]
    return []


def _top_level(body: list[ast.stmt], facts: Facts) -> None:
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            facts.defines.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                facts.assigns.update(_targets(target))
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            facts.assigns.update(_targets(node.target))
        elif isinstance(node, (ast.If, ast.Try)):  # guarded definitions (e.g. optional imports)
            for part in ("body", "orelse", "finalbody"):
                _top_level(getattr(node, part, []) or [], facts)
            for handler in getattr(node, "handlers", []):
                _top_level(handler.body, facts)


def _markers(code: str, facts: Facts) -> None:
    depth = 0
    for number, line in enumerate(code.splitlines(), 1):
        text = line.strip()
        if text.startswith(START):
            if depth:
                facts.block_error = f"line {number}: EVOLVE-BLOCK-START inside an open block (blocks cannot nest)"
                return
            depth = 1
        elif text.startswith(END):
            if not depth:
                facts.block_error = f"line {number}: EVOLVE-BLOCK-END without a matching START"
                return
            depth = 0
            facts.blocks += 1
    if depth:
        facts.block_error = "an EVOLVE-BLOCK-START has no matching EVOLVE-BLOCK-END"


def _is_clock(value: ast.AST) -> bool:
    return isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr in CLOCKS


def _third_party(node: ast.stmt) -> bool:
    names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
        [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
    return any(n.split(".")[0] not in sys.stdlib_module_names for n in names if n)


def _clock(tree: ast.Module, facts: Facts) -> None:
    """Contract point 3: a module-level `NAME = time.monotonic()` (or perf_counter), before any third-party import,
    read inside a function."""
    seen_third_party = False
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and _third_party(node):
            seen_third_party = True
        elif isinstance(node, ast.Assign) and _is_clock(node.value) and not facts.start_clock:
            names = [n for t in node.targets for n in _targets(t)]
            if names:
                facts.start_clock, facts.clock_late = names[0], seen_third_party
    if facts.start_clock:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if any(isinstance(n, ast.Name) and n.id == facts.start_clock and isinstance(n.ctx, ast.Load)
                       for n in ast.walk(node)):
                    facts.clock_used = True
                    break


def analyse(code: str) -> Facts:
    """Facts of parseable code (raises SyntaxError otherwise)."""
    tree = ast.parse(code)
    facts = Facts()
    _top_level(tree.body, facts)
    _clock(tree, facts)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "separate":
            facts.calls_separate = True
        elif isinstance(node, ast.Import):
            if any(a.name == m or a.name.startswith(m + ".") for a in node.names for m in MIP_MODULES):
                facts.mip_api = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = node.module
            if any(module == m or module.startswith(m + ".") for m in MIP_MODULES):
                facts.mip_api = True
            elif module.startswith("scipy.optimize") and any(a.name in MIP_NAMES for a in node.names):
                facts.mip_api = True
            elif module == "ortools" and any(a.name in ("linear_solver", "math_opt") for a in node.names):
                facts.mip_api = True
        elif isinstance(node, ast.Attribute) and node.attr in MIP_NAMES:
            facts.mip_api = True
    _markers(code, facts)
    return facts


def syntax_error(code: str) -> str | None:
    """A model-facing description of a syntax error, or None."""
    try:
        ast.parse(code)
    except SyntaxError as error:
        where = f"line {error.lineno}" + (f", column {error.offset}" if error.offset else "")
        source = (error.text or "").rstrip()
        return f"SyntaxError at {where}: {error.msg}" + (f"\n    {source}" if source else "")
    except ValueError as error:  # e.g. null bytes
        return f"The code cannot be parsed: {error}"
    return None


def contract_gaps(facts: Facts, *, needs_mip: bool) -> list[str]:
    """Contract points a run cannot show. A runnable solver with gaps is still usable, so these are
    repaired while the budget allows and otherwise recorded."""
    gaps = []
    if "separate" in facts.defines:
        gaps.append("The solver defines `separate`; remove it (the harness provides it).")
    if facts.block_error:
        gaps.append(f"Evolve markers are malformed: {facts.block_error}.")
    elif not facts.blocks:
        gaps.append("No `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` block marks the parts worth evolving.")
    if needs_mip and not facts.exports_model:
        gaps.append("The method builds an explicit MIP, but the MIP extension is incomplete; missing: "
                    + ", ".join(facts.missing_exports()) + ".")
    gaps += clock_gaps(facts)
    return gaps


def clock_gaps(facts: Facts) -> list[str]:
    """Contract point 3: the time budget is measured from process start."""
    if not facts.start_clock:
        return ["No module-level start clock: the module's first two lines must be `import time` and "
                "`_START = time.monotonic()` (before every other import), and solve() must compute "
                "deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0) (contract point 3)."]
    gaps = []
    if facts.clock_late:
        gaps.append(f"The start clock `{facts.start_clock}` is taken after a third-party import, so start-up and "
                    "imports escape the time budget: take it right after `import time`, before every other import "
                    "(contract point 3).")
    if not facts.clock_used:
        gaps.append(f"The start clock `{facts.start_clock}` is never read: compute the deadline from it in solve() "
                    "(deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0); contract point 3).")
    return gaps


def code_names(code: str) -> set[str]:
    """Top-level names a module defines or assigns (for clash checks between solver and module)."""
    facts = Facts()
    _top_level(ast.parse(code).body, facts)
    return facts.names - {"__all__"}
