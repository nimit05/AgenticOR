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
