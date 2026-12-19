"""Static checks on generated code before it runs. Standard library only (the OpenEvolve workers use it).
Owner: INFRA agent.

The official sandbox is the real boundary; this filter keeps generated code inside the Main-track rules
(no network, no file access, no process control, open-source packages only) without banning ordinary
Python (classes with __init__, json, dataclasses, threading are fine).

Allowed imports: the standard library (sys.stdlib_module_names) minus the DENIED groups below and minus
private modules (names starting with "_", except __future__), plus ALLOWED_PACKAGES minus a few of their
file-access or native-code submodules. Every rejection message is written for the model: it names the
line and says what to change.
"""

from __future__ import annotations

import ast
import re
import sys

ALLOWED_PACKAGES = frozenset({"numpy", "scipy", "pandas", "networkx", "ortools", "pulp", "highspy", "pyomo"})

# Denied modules by reason, each with the fix the model is told. A dotted entry also denies its
# submodules ("concurrent.interpreters" runs code in sub-interpreters, while concurrent.futures stays
# allowed). Allowed on purpose: threading, queue, concurrent.futures, json, time, random, math, itertools,
# collections, heapq, bisect, functools, dataclasses, typing, copy, warnings, traceback, ast, re, csv,
# zlib, statistics, fractions, decimal and the rest of the standard library.
DENIED: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("operating-system and process control",
     "use time.monotonic() for the deadline, math.inf for infinity, an iterative algorithm instead of deep "
     "recursion, and threads (threading, concurrent.futures.ThreadPoolExecutor) with at most 2 workers",
     frozenset({"os", "sys", "subprocess", "multiprocessing", "concurrent.interpreters", "signal", "resource",
                "pty", "tty", "termios", "fcntl", "posix", "nt", "pwd", "grp", "platform", "sysconfig", "mmap",
                "select", "selectors", "faulthandler", "syslog", "msvcrt", "winreg", "winsound", "getpass",
                "shlex", "cmd", "posixpath", "ntpath", "genericpath", "nturl2path", "stat"})),
    ("file-system access",
     "do not read or write files: the input arrives as arguments and the result is returned "
     "(json.dumps/json.loads work on strings; use print() for diagnostics)",
     frozenset({"io", "pathlib", "shutil", "tempfile", "glob", "fileinput", "filecmp", "linecache", "codecs",
                "tokenize", "zipfile", "tarfile", "gzip", "bz2", "lzma", "compression", "zipimport", "logging",
                "configparser", "netrc", "mailbox", "mimetypes", "gettext", "xml", "pyexpat", "wave", "sunau",
                "chunk", "plistlib"})),
    ("network access",
     "the sandbox has no network",
     frozenset({"socket", "ssl", "socketserver", "http", "urllib", "ftplib", "smtplib", "poplib", "imaplib",
                "nntplib", "telnetlib", "xmlrpc", "wsgiref", "webbrowser", "email", "asyncio", "antigravity"})),
    ("dynamic code loading or introspection",
     "write plain Python: no dynamic imports, code objects, frames, debuggers, profilers or GUIs",
     frozenset({"importlib", "inspect", "gc", "code", "codeop", "dis", "opcode", "builtins", "ctypes", "runpy",
                "pkgutil", "modulefinder", "site", "pydoc", "pydoc_data", "pdb", "bdb", "trace", "cProfile",
                "profile", "pstats", "symtable", "pyclbr", "py_compile", "compileall", "tabnanny", "ensurepip",
                "venv", "zipapp", "idlelib", "tkinter", "turtle", "turtledemo", "curses", "readline",
                "rlcompleter", "doctest", "unittest", "test", "lib2to3", "distutils", "this"})),
    ("serialization to disk",
     "keep data in memory (json.dumps/json.loads work on strings)",
     frozenset({"pickle", "pickletools", "marshal", "shelve", "dbm", "sqlite3", "copyreg"})),
    ("command-line parsing",
     "the fixed loader handles the command line; define only the required function",
     frozenset({"argparse", "getopt", "optparse"})),
    ("file access or native code inside an allowed package",
     "use the package's in-memory API only",
     frozenset({"numpy.f2py", "numpy.ctypeslib", "numpy.distutils", "numpy.testing", "scipy.io",
                "scipy.datasets", "pandas.io", "networkx.readwrite", "networkx.drawing"})),
)

STDLIB = frozenset(sys.stdlib_module_names)

# Built-in names that may not be referenced (unless the code defines or imports that name itself).
BANNED_BUILTINS = frozenset({"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals",
                             "locals", "vars", "exit", "quit"})
# Attribute names (and string literals, e.g. for getattr) that reach interpreter internals.
BANNED_ATTRIBUTES = frozenset({"__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__",
                               "__loader__", "__spec__", "f_globals", "f_locals", "f_back", "f_builtins",
                               "tb_frame", "gi_frame", "cr_frame", "ag_frame"})
# Method names that read or write files in numpy, pandas, HiGHS, PuLP or OR-Tools.
FILE_METHODS = frozenset({"tofile", "fromfile", "savetxt", "loadtxt", "genfromtxt", "savez", "savez_compressed",
                          "memmap", "read_csv", "to_csv", "read_pickle", "to_pickle", "read_excel", "to_excel",
                          "read_parquet", "to_parquet", "read_hdf", "to_hdf", "read_feather", "to_feather",
                          "read_sql", "to_sql", "read_table", "read_fwf", "writeModel", "readModel",
                          "writeSolution", "readSolution", "writeBasis", "readBasis", "writeLP", "writeMPS",
                          "fromMPS", "ExportToFile"})
# Module-level functions that touch files: exact names, or prefixes ending in "_" (np.save, nx.write_gml).
_FILE_FUNCTIONS = {"numpy": ("save", "load"), "pandas": ("read_",), "networkx": ("read_", "write_")}
COMMERCIAL = re.compile(r"(?<![a-z0-9])(gurobi|docplex|cplex|mosek|xpress|knitro|copt|hexaly|localsolver)")
_COMMERCIAL_FIX = "use HiGHS (highspy or scipy.optimize.milp), OR-Tools or PuLP with CBC"
_FILE_FIX = "keep all data in memory"
_INTERNALS_FIX = "remove it; plain attribute access and classes with dunder methods are fine"

# The parameters of each known entry point, for messages.
_SIGNATURES = {"solve": "instance, time_limit_s", "separate": "instance, point, round_index",
               "generate": "seed, scale"}
# A solver body must not define the A4 hook, and an A4 module must not define the solver.
_RESERVED = {"solve": ("separate", "the engine provides the default separate() hook and an A4 module "
                                   "replaces it; remove this definition"),
             "separate": ("solve", "an A4 strengthening module defines only separate(instance, point, "
                                   "round_index) and private helpers; remove this definition")}
_BUILTIN_FIX = {
    "open": "the input arrives as arguments and the result is returned; no file access",
    "input": "there is no console; everything arrives as arguments",
    "exit": "return the best result found instead of exiting",
    "quit": "return the best result found instead of exiting",
    "breakpoint": "remove debugging calls",
    "eval": "write the logic directly (ast.literal_eval parses literals)",
    "exec": "write the logic directly",
    "compile": "write the logic directly (re.compile is fine)",
    "__import__": "use a plain import statement at the top of the module",
    "globals": "pass values explicitly or keep them in a module-level dict",
    "locals": "pass values explicitly",
    "vars": "use obj.__dict__ or dataclasses.asdict",
}
MAX_PROBLEMS = 12

Problem = tuple[int, str, str]  # (line or 0, what is wrong, how to fix it)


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
    (gurobi, cplex, mosek, xpress, knitro, copt, hexaly).

    Also: a solver (entry "solve") may not define `separate` and an A4 module (entry "separate") may not
    define `solve`; `exit`/`quit` are refused; extra parameters with defaults and *args are accepted."""
    tree = _parse(code)
    problems = _entry_problems(tree, entry, arity) + _Scan(tree).problems()
    packages = _imported(tree)
    if "highspy" in packages and "ortools" in packages:
        problems.append((max(packages["highspy"], packages["ortools"]),
                         "imports both highspy and ortools, which cannot be loaded in one process in the official "
                         "image", "keep one of them (scipy.optimize.milp has its own HiGHS and works with either)"))
    if problems:
        raise Unsafe(_message(problems))


def imports(code: str) -> set[str]:
    """Top-level package names the code imports."""
    return set(_imported(_parse(code)))


# --------------------------------------------------------------------------------------------- helpers


def _message(problems: list[Problem]) -> str:
    """One line per problem, ordered by line; each fix is spelled out the first time it is needed."""
    unique = sorted(set(problems))
    lines, said = [], set()
    for line, what, fix in unique[:MAX_PROBLEMS]:
        where = f"line {line}: " if line else ""
        lines.append(f"- {where}{what}" + (f" ({fix})." if fix in said else f". Fix: {fix}."))
        said.add(fix)
    if len(unique) > MAX_PROBLEMS:
        lines.append(f"- ... and {len(unique) - MAX_PROBLEMS} more; check the rest of the code for the same mistakes.")
    return "The code was rejected by the static safety check. Fix every point:\n" + "\n".join(lines)


def _parse(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise Unsafe("The code is empty: return the complete module in one ```python block.")
    try:
        return ast.parse(code)
    except SyntaxError as error:
        where = f"line {error.lineno}: " if error.lineno else ""
        text = (error.text or "").strip()
        raise Unsafe(f"The code does not parse. {where}{error.msg}" + (f" in `{text[:120]}`" if text else "")
                     + ". Return valid Python 3 source.") from None
    except (ValueError, RecursionError) as error:  # null bytes, absurd nesting
        raise Unsafe(f"The code does not parse: {error}. Return valid Python 3 source.") from None


def _imported(tree: ast.AST) -> dict[str, int]:
    """Top-level package -> first line importing it (absolute imports only)."""
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names = [node.module]
        else:
            continue
        for name in names:
            top = name.split(".")[0]
            found[top] = min(found.get(top, node.lineno), node.lineno)
    return found


def _module_problem(name: str) -> tuple[str, str] | None:
    """(what, fix) if importing the dotted module `name` is not allowed, else None."""
    for reason, fix, modules in DENIED:
        if any(name == m or name.startswith(m + ".") for m in modules):
            return f"`{name}` is not allowed ({reason})", fix
    top = name.split(".")[0]
    if top == "__future__" or top in ALLOWED_PACKAGES:
        return None
    if top.startswith("_"):
        return f"`{name}` is a private module and is not allowed", "use the public standard library instead"
    if top in STDLIB:
        return None
    if COMMERCIAL.search(top.lower()):
        return f"`{name}` is a commercial solver and is not available", _COMMERCIAL_FIX
    return (f"`{name}` is not installed in the sandbox",
            f"use only the standard library and {', '.join(sorted(ALLOWED_PACKAGES))}")


def _file_function(module: str, name: str) -> tuple[str, str] | None:
    """(what, fix) if `module.name` is a package-level function that reads or writes files."""
    if "." in module:
        return None
    for prefix in _FILE_FUNCTIONS.get(module, ()):
        if name == prefix or (prefix.endswith("_") and name.startswith(prefix)):
            return f"`{module}.{name}` reads or writes files, which is not allowed", _FILE_FIX
    return None


def _entry_problems(tree: ast.Module, entry: str, arity: int) -> list[Problem]:
    params = _SIGNATURES.get(entry, f"{arity} positional parameters")
    wanted = f"`def {entry}({params})`"
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    defs = [n for n in tree.body if isinstance(n, functions) and n.name == entry]
    problems: list[Problem] = []
    if not defs:
        problems.append((0, f"there is no top-level function `{entry}`",
                         f"define {wanted} at module level, not inside a class, another function or an if/try"))
    elif len(defs) > 1:
        lines = ", ".join(str(d.lineno) for d in defs)
        problems.append((defs[-1].lineno, f"`{entry}` is defined {len(defs)} times (lines {lines})",
                         "keep exactly one definition"))
    for n in tree.body:
        if not isinstance(n, functions):
            for line in _module_stores(n, entry):
                problems.append((line, f"`{entry}` is reassigned at module level", f"define it once with {wanted}"))
    for d in defs[:1]:
        if isinstance(d, ast.AsyncFunctionDef):
            problems.append((d.lineno, f"`{entry}` is an `async def`", "make it a plain `def`"))
        args = d.args
        positional = len(args.posonlyargs) + len(args.args)
        required = positional - len(args.defaults)
        if not (required <= arity and (args.vararg is not None or positional >= arity)):
            problems.append((d.lineno, f"`{entry}` takes {positional} positional parameters, not {arity}",
                             f"use the signature {wanted}"))
        if any(default is None for default in args.kw_defaults):
            problems.append((d.lineno, f"`{entry}` has a keyword-only parameter without a default",
                             f"it is called as {entry}({params}); give extra parameters defaults"))
    reserved = _RESERVED.get(entry)
    if reserved:
        for n in tree.body:
            if isinstance(n, functions) and n.name == reserved[0]:
                problems.append((n.lineno, f"defines `{reserved[0]}`", reserved[1]))
    return problems


def _module_stores(node: ast.AST, name: str) -> list[int]:
    """Lines where a module-level statement assigns `name` (not looking into classes or functions)."""
    if isinstance(node, ast.Name):
        return [node.lineno] if node.id == name and isinstance(node.ctx, ast.Store) else []
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return []
    return [line for child in ast.iter_child_nodes(node) for line in _module_stores(child, name)]


class _Scan:
    """One pass over the tree for imports, banned names, attributes, strings and `__main__` blocks."""

    def __init__(self, tree: ast.Module):
        self.tree = tree
        self.found: list[Problem] = []
        self.bound: set[str] = set()  # names the code assigns or defines itself (they shadow built-ins)
        self.aliases: dict[str, str] = {}  # local name -> the dotted module or object it was imported as
        self.docstrings: set[int] = set()  # ids of bare string statements (docstrings, string comments)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                self.bound.add(node.id)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.bound.add(node.name)
            elif isinstance(node, ast.arg):
                self.bound.add(node.arg)
            elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and getattr(node, "name", None):
                self.bound.add(node.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    local = a.asname or a.name.split(".")[0]
                    self.aliases[local] = a.name if a.asname else local
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                for a in node.names:
                    self.aliases[a.asname or a.name] = f"{node.module}.{a.name}"
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, str):
                self.docstrings.add(id(node.value))

    def add(self, node: ast.AST, problem: tuple[str, str] | None) -> None:
        if problem:
            self.found.append((getattr(node, "lineno", 0), *problem))

    def problems(self) -> list[Problem]:
        for node in ast.walk(self.tree):
            method = getattr(self, "_" + type(node).__name__, None)
            if method:
                method(node)
        return self.found

    def _Import(self, node: ast.Import) -> None:
        for a in node.names:
            self.add(node, _module_problem(a.name))

    def _ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level or not node.module:
            self.add(node, ("relative imports are not available", "the code is a single file; import only the "
                                                                  "standard library and allowed packages"))
            return
        problem = _module_problem(node.module)
        if problem:
            self.add(node, problem)
            return
        for a in node.names:  # `from concurrent import interpreters`, `from numpy import save`
            self.add(node, _module_problem(f"{node.module}.{a.name}") or _file_function(node.module, a.name))

    def _Name(self, node: ast.Name) -> None:
        if node.id in BANNED_BUILTINS and node.id not in self.bound and node.id not in self.aliases:
            self.add(node, (f"`{node.id}` is not allowed (no dynamic code, files, console or interpreter access)",
                            _BUILTIN_FIX[node.id]))
        elif node.id in BANNED_ATTRIBUTES:
            self.add(node, (f"`{node.id}` reaches interpreter internals", _INTERNALS_FIX))
        self._commercial(node, node.id)

    def _Attribute(self, node: ast.Attribute) -> None:
        if node.attr in BANNED_ATTRIBUTES:
            self.add(node, (f"`.{node.attr}` reaches interpreter internals", _INTERNALS_FIX))
        elif node.attr in FILE_METHODS:
            self.add(node, (f"`.{node.attr}` reads or writes files, which is not allowed", _FILE_FIX))
        elif isinstance(node.value, ast.Name) and node.value.id in self.aliases and node.value.id not in self.bound:
            dotted = self.aliases[node.value.id]  # np.save, scipy.io, nx.write_gml
            inside = dotted.split(".")[0] in ALLOWED_PACKAGES
            self.add(node, (_module_problem(f"{dotted}.{node.attr}") if inside else None)
                     or _file_function(dotted, node.attr))
        self._commercial(node, node.attr)

    def _Constant(self, node: ast.Constant) -> None:
        if not isinstance(node.value, str) or id(node) in self.docstrings:
            return
        if node.value in BANNED_ATTRIBUTES:
            self.add(node, (f"the string {node.value!r} reaches interpreter internals", _INTERNALS_FIX))
        self._commercial(node, node.value)

    def _Compare(self, node: ast.Compare) -> None:
        sides = [node.left, *node.comparators]
        if any(isinstance(s, ast.Name) and s.id == "__name__" for s in sides) and \
                any(isinstance(s, ast.Constant) and s.value == "__main__" for s in sides):
            self.add(node, ("has an `if __name__ == \"__main__\":` block",
                            "remove it: the fixed loader is appended mechanically and calls the entry function"))

    def _commercial(self, node: ast.AST, text: str) -> None:
        match = COMMERCIAL.search(text.lower())
        if match:
            self.add(node, (f"names the commercial solver `{match.group(1)}`, which is not available", _COMMERCIAL_FIX))
