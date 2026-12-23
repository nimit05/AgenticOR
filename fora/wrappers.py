"""Known wrapper formats of composed solver files: recognition and exact recomposition (plan task 2; issue register
03, 04, 20). Standard library only (imports only fora.engine). Generic: nothing here names a problem.

A composed solve.py is fixed framework text around the solver: a HEADER before it (the hooks every program starts
with) and a FOOTER after it (the command-line loader). The text in between is the solver as its author's reply made
it. FORMATS is the versioned table (TABLE_VERSION) of every wrapper this framework or its predecessor wrote:

    fora-<loader>            fora.engine.compose: DEFAULT_HOOKS + body + "\\n" + one of engine.LOADERS ("fora-compact-1",
                             "fora-legacy-2", "fora-legacy-1"); the body is the solver text compose() takes (with an A4
                             module and its family guard, when the bytes carry one)
    legacy-generate-cuts-1   the earlier pipeline (the archived submissions of 19 December 2026): its default cut hook
                             LEGACY_CUT_HOOK (`def generate_cuts(instance): return []`) + body + the starter toolkit's
                             loader STARTER_DATA_LOADER (frontieror.tools.DATA_LOADER, byte for byte), no separator

recognize(text, sha256=) is the ONE recognition every caller uses (coordinator.recovered_body, the feasibility-repair
seed, registry._recomposition, historical C5): it accepts a format only when EXACTLY ONE table entry frames the bytes,
the text inside is not itself a wrapped program (double wrapping: a __main__ block, a known header again at its
start or a known footer at its end) and composing that body again with the same entry reproduces the ENTIRE original
byte sequence and its SHA-256 (and, when given, the recorded SHA-256). Anything else is "unknown" (no editable source:
replay only, or A2's recorded migration), "ambiguous", "double-wrapped", "empty", "mismatch" or "unreadable", never
guessed.

What a recognized body is for: an editable repair parent ("source", the text engine.compose takes as a solver body).
For a fora format that is the body itself. A legacy format's header is not fora's (its solver calls generate_cuts,
which fora's DEFAULT_HOOKS do not define), so its source KEEPS the legacy header verbatim before the body: composing
the source with fora's engine then runs the same solver text under fora's hooks and loader. The ORIGINAL bytes stay
what is measured, recorded and released (callers keep them as exact bytes); recognition never changes eligibility, a
suspension or a verdict. A change of any entry's fixed text is a new entry with a new name and a new TABLE_VERSION
(old bytes must keep reproducing).

recompose(text, sha256=, loader=) (plan task 9) derives the NEW bytes of a recognized composition with fora's
engine.compose and a given loader (registry.requalify_loader's route when no recorded candidate exists): a fora format
keeps every byte before its loader; a foreign format keeps its own hook and body verbatim after fora's DEFAULT_HOOKS;
and no name the changed fixed text binds may be one the solver reads (rebound: the earlier loaders bind module
globals, fora's hooks bind `separate`), else "unsafe". registry.verify_recomposition repeats it from the original's
stored bytes as the exact-byte check of a recorded recomposition.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from fora import engine

TABLE_VERSION = 1  # bump with every change of FORMATS (a new entry, never an edit of an old one's text)

# The earlier pipeline's default cut hook (its A4 analogue of engine.DEFAULT_HOOKS), as its composed files begin.
LEGACY_CUT_HOOK = "def generate_cuts(instance):\n    return []\n\n"
# The starter toolkit's loader (frontieror.tools.DATA_LOADER), frozen here byte for byte: recognition of old bytes
# must not move with a later toolkit (tests/test_loader_compact.py checks it against the toolkit's constant).
STARTER_DATA_LOADER = """

if __name__ == "__main__":
    import argparse, json

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    with open(args.instance) as file:
        instance = json.load(file)

    solution = solve(instance, int(args.time_limit))

    with open(args.output, "w") as file:
        json.dump(solution, file, default=_plain, allow_nan=False)
"""

RECOGNIZED, UNKNOWN, AMBIGUOUS, DOUBLE, EMPTY, MISMATCH, UNREADABLE = (
    "recognized", "unknown", "ambiguous", "double-wrapped", "empty", "mismatch", "unreadable")


def digest_of(data: bytes | str) -> str:
    """SHA-256 of bytes, or of text encoded as UTF-8."""
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


@dataclass(frozen=True)
class Wrapper:
    """One known wrapper: fixed `header` and `footer` text around the body. `loader`: the engine.LOADERS name of a fora
    format (composed by engine.compose), None for a foreign one (header + body + footer, nothing else). `keep_header`:
    the editable source keeps the header (its hook is not fora's DEFAULT_HOOKS)."""
    name: str
    header: str
    footer: str
    hooks: tuple[str, ...]
    origin: str
    loader: str | None = None
    keep_header: bool = False

    def compose(self, body: str) -> str:
        """The exact bytes this wrapper makes of `body` (a fora format: engine.compose with its loader)."""
        if self.loader is not None:
            return engine.compose(body, None, loader=self.loader)
        return self.header + body + self.footer

    def digest(self) -> str:
        """SHA-256 of the fixed text (header, NUL, footer): what a table entry stands for."""
        return digest_of(self.header + "\0" + self.footer)


def _fora_formats() -> tuple[Wrapper, ...]:
    return tuple(Wrapper(name=f"fora-{engine.loader_version(name)}", header=engine.DEFAULT_HOOKS, footer=text,
                         hooks=("separate",), loader=name,
                         origin=f"fora.engine.compose with the {engine.loader_version(name)} loader")
                 for name, text in engine.LOADERS.items())


FORMATS: tuple[Wrapper, ...] = (*_fora_formats(), Wrapper(
    name="legacy-generate-cuts-1", header=LEGACY_CUT_HOOK, footer=STARTER_DATA_LOADER, hooks=("generate_cuts",),
    keep_header=True, origin="the earlier pipeline: its generate_cuts hook, the body, then the starter toolkit's "
                             "frontieror.tools.DATA_LOADER"))
BY_NAME = {w.name: w for w in FORMATS}


def table() -> dict:
    """The table as data (recorded with every recognition that matters): version and each entry's name, origin, hooks,
    loader and fixed-text digest."""
    return {"version": TABLE_VERSION, "formats": [{"name": w.name, "origin": w.origin, "hooks": list(w.hooks),
                                                   "loader": w.loader, "keep_header": w.keep_header,
                                                   "digest": w.digest()} for w in FORMATS]}


def _wrapped(middle: str) -> str | None:
    """Why the text between a header and a footer is itself a wrapped program (None: it is not)."""
    if engine.MAIN_GUARD in middle:
        return "the body holds a __main__ block (a loader inside the body)"
    head, tail = middle.lstrip(), middle.rstrip()
    for w in FORMATS:
        if w.header.strip() and head.startswith(w.header.strip()):
            return f"the body starts with the {w.name} header again"
        if w.footer.strip() and tail.endswith(w.footer.strip()):
            return f"the body ends with the {w.name} footer"
    return None


def compose(name: str, body: str) -> str:
    """The bytes the table entry `name` makes of `body` (the inverse of recognize's "body")."""
    return BY_NAME[name].compose(body)


def recognize(data: bytes | str, *, sha256: str | None = None) -> dict:
    """The wrapper of composed bytes (module docstring). Returns {"table": TABLE_VERSION, "outcome", "format",
    "loader" (engine.LOADERS name of a fora format, else None), "hooks", "origin", "body" (the text the format composes
    from), "source" (the editable solver text for engine.compose, legacy header kept), "sha256" (of the given bytes),
    "recomposed_sha256", "matches" (every entry whose header and footer frame the bytes), "why"}. "source" and "body"
    are None unless the outcome is "recognized". `sha256`: the hash the bytes are recorded under (a changed byte is a
    "mismatch")."""
    out = {"table": TABLE_VERSION, "outcome": UNKNOWN, "format": None, "loader": None, "hooks": [], "origin": None,
           "body": None, "source": None, "sha256": None, "recomposed_sha256": None, "matches": [], "why": ""}
    if isinstance(data, (bytes, bytearray)):
        raw = bytes(data)
        try:
            text = raw.decode()
        except UnicodeDecodeError as error:
            return out | {"outcome": UNREADABLE, "sha256": digest_of(raw), "why": f"not UTF-8 text: {error}"}
    else:
        text = str(data or "")
        raw = text.encode()
    digest = digest_of(raw)
    out["sha256"] = digest
    if sha256 and sha256 != digest:
        return out | {"outcome": MISMATCH, "why": f"the bytes hash to {digest[:12]}, not to the recorded {sha256[:12]} "
                                                   "(a changed byte): nothing is recovered from them"}
    matches = [w for w in FORMATS if len(text) >= len(w.header) + len(w.footer)
               and text.startswith(w.header) and text.endswith(w.footer)]
    out["matches"] = [w.name for w in matches]
    if not matches:
        return out | {"why": f"no entry of the wrapper table (version {TABLE_VERSION}: "
                             f"{', '.join(BY_NAME)}) frames these bytes: no editable source (replay only, or A2's "
                             "recorded migration)"}
    if len(matches) > 1:
        return out | {"outcome": AMBIGUOUS, "why": f"several table entries frame these bytes ({out['matches']}): "
                                                    "ambiguous, nothing is recovered"}
    w = matches[0]
    out |= {"format": w.name, "loader": w.loader, "hooks": list(w.hooks), "origin": w.origin}
    middle = text[len(w.header):len(text) - len(w.footer)]
    if not middle.strip():
        return out | {"outcome": EMPTY, "why": f"nothing between the {w.name} header and footer"}
    nested = _wrapped(middle)
    if nested:
        return out | {"outcome": DOUBLE, "why": f"double wrapping: {nested}"}
    body = middle.rstrip() if w.loader is not None else middle
    again = w.compose(body)
    out["recomposed_sha256"] = digest_of(again)
    if again != text or out["recomposed_sha256"] != digest:
        return out | {"outcome": MISMATCH, "why": f"composing the body again with {w.name} does not reproduce the "
                                                   "exact bytes: nothing is recovered"}
    return out | {"outcome": RECOGNIZED, "body": body, "source": (w.header + body) if w.keep_header else body,
                  "why": f"{w.name}: the body recomposes to the exact bytes (sha256 {digest[:12]})"}


def source_of(data: bytes | str, *, sha256: str | None = None) -> str | None:
    """The editable solver text of composed bytes (recognize's "source"), None unless they are recognized."""
    found = recognize(data, sha256=sha256)
    return found["source"] if found["outcome"] == RECOGNIZED else None


# ---------------------------------------------------------------------------------------------- recomposition
#
# Plan task 9 (registry.requalify_loader): composed bytes whose answer was over the size limit under a spaced loader
# are recomposed with fora's engine.compose and the current (compact) loader into NEW bytes. What changes is fixed
# framework text only, and that is checked, never assumed:
#   a fora format     the bytes before the loader stay byte-identical; only the loader is replaced
#   a foreign format  (legacy-generate-cuts-1) the original's bytes before its loader (its own hook and the body) stay
#                     verbatim, fora's DEFAULT_HOOKS come first, then "\n" and fora's loader (a trailing run of
#                     whitespace before the old loader, if any, becomes that one newline: engine.compose's rule)
# and no name that the fixed text puts in front or replaces after the solver is one the solver READS (rebound()): the
# earlier loaders bind module globals (`args`, `parser`, `_name`, ...) that a function of the solver could read when
# solve() runs, and fora's hooks bind `separate`. Such bytes are refused ("unsafe"), never guessed.

UNSAFE, CURRENT, RECOMPOSABLE = "unsafe", "current loader", "recomposable"


def _symbols(text: str):
    import symtable  # standard library; only recomposition needs it

    return symtable.symtable(text, "<composed>", "exec")


def bound_names(text: str) -> set[str]:
    """The names a module's top level binds (def, class, import, assignment), e.g. a loader's globals."""
    return {s.get_name() for s in _symbols(text).get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}


def read_names(text: str) -> tuple[set[str], set[str]]:
    """(the names a module's top level reads, the names its functions and classes read as globals)."""
    table = _symbols(text)
    top = {s.get_name() for s in table.get_symbols() if s.is_referenced()}
    inner: set[str] = set()
    stack = list(table.get_children())
    while stack:
        child = stack.pop()
        inner |= {s.get_name() for s in child.get_symbols() if s.is_referenced() and s.is_global()}
        stack += child.get_children()
    return top, inner


def rebound(kept: str, *, prepended: str, old_footer: str, new_footer: str) -> list[str]:
    """The names a recomposition would change for the solver text `kept` (the original's bytes before its loader):
    those the `prepended` text binds and `kept` reads without binding them itself, and those either loader binds at the
    top level that a function of `kept` reads as a global (a loader runs before solve() is called). Empty: only fixed
    text the solver never reads changes. A text that does not parse is reported, never passed."""
    try:
        top, inner = read_names(kept)
        own = bound_names(kept)
        added = bound_names(prepended) if prepended else set()
        loaders = bound_names(old_footer) | bound_names(new_footer)
    except (SyntaxError, ValueError) as error:
        return [f"<the text cannot be analysed: {type(error).__name__}: {error}>"]
    return sorted(((top | inner) & added - own) | (inner & loaders))


def recompose(data: bytes | str, *, sha256: str | None = None, loader: str = "current") -> dict:
    """The NEW bytes recognized composed bytes become with fora's engine.compose and `loader` (an engine.LOADERS name,
    default the current one), by the rule of the section comment above. Read only. {"table", "outcome", "format",
    "loader" (the original's engine.LOADERS name; None for a foreign format), "source" (the editable solver text the
    new bytes are composed from), "text" (the new bytes), "kept_sha256" (SHA-256 of the original before its loader),
    "identical_before_loader", "prepended" ({"what", "sha256"} or None), "rebound", "why"}; outcome "recomposable",
    "current loader" (it already ends with `loader`), "unsafe" (rebound names) or recognize's refusal."""
    found = recognize(data, sha256=sha256)
    out = {"table": TABLE_VERSION, "outcome": found["outcome"], "format": found["format"], "loader": found["loader"],
           "source": None, "text": None, "kept_sha256": None, "identical_before_loader": None, "prepended": None,
           "rebound": [], "why": found["why"]}
    if found["outcome"] != RECOGNIZED:
        return out
    w = BY_NAME[found["format"]]
    text = bytes(data).decode() if isinstance(data, (bytes, bytearray)) else str(data)
    out["source"] = found["source"]
    if w.loader is not None and engine.loader_version(w.loader) == engine.loader_version(loader):
        return out | {"outcome": CURRENT, "why": f"{w.name}: it already ends with the {engine.loader_version(loader)} "
                                                 "loader: nothing to recompose"}
    kept = text[:len(text) - len(w.footer)]
    prepended = "" if w.loader is not None else engine.DEFAULT_HOOKS
    footer = engine.LOADERS[loader]
    fresh = engine.compose(found["source"], None, loader=loader)
    rule = (kept if w.loader is not None else kept.rstrip() + "\n")
    if fresh != prepended + rule + footer:  # engine.compose's own rule; a difference means a changed composition
        return out | {"outcome": MISMATCH, "why": f"{w.name}: the recomposition is not the original before its loader "
                                                   "between fixed framework text: refused"}
    names = rebound(kept, prepended=prepended, old_footer=w.footer, new_footer=footer)
    out |= {"kept_sha256": digest_of(kept), "identical_before_loader": not prepended,
            "prepended": {"what": "fora engine.DEFAULT_HOOKS", "sha256": digest_of(prepended)} if prepended else None,
            "rebound": names}
    if names:
        return out | {"outcome": UNSAFE, "why": f"{w.name}: the fixed text the recomposition changes binds name(s) "
                                                f"{names} that the solver reads: its behaviour could change beyond "
                                                "the answer's serialization; refused"}
    where = ("the bytes before the loader identical" if not prepended else
             "the original's bytes before its loader kept verbatim after fora's fixed hooks")
    return out | {"outcome": RECOMPOSABLE, "text": fresh,
                  "why": f"{w.name}: recomposed with the {engine.loader_version(loader)} loader, {where}; no name the "
                         "solver reads changes"}
