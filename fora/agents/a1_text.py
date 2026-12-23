"""Reply parsing and prompt-size helpers shared by A1 and A2. Standard library only. Owner: A1A2 agent.

Fenced blocks are found by scanning lines (an opening fence with an optional language tag, then a line that
is only a closing fence), so a reply holding a ```python block and a ```json block in either order yields
both. The text of a block is returned exactly as the model wrote it.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from fora import llm, problem as problems
from fora.types import Problem

_OPEN = re.compile(r"^\s*(`{3,}|~{3,})\s*([\w.+-]*)[^`]*$")
PYTHON_TAGS = ("python", "py", "python3")


def blocks(text: str) -> list[tuple[str, str]]:
    """Every fenced block of `text` as (language tag in lower case, body). An unterminated final block
    runs to the end of the text."""
    found: list[tuple[str, str]] = []
    fence, tag, body = None, "", []
    for line in text.splitlines():
        if fence is None:
            match = _OPEN.match(line)
            if match:
                fence, tag, body = match.group(1), match.group(2).lower(), []
        elif line.strip() and set(line.strip()) == {fence[0]} and len(line.strip()) >= len(fence):
            found.append((tag, "\n".join(body)))
            fence = None
        else:
            body.append(line)
    if fence is not None and body:
        found.append((tag, "\n".join(body)))
    return found


def _parses(code: str) -> bool:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    return True


def code_block(text: str) -> str:
    """The solver code of a reply: the longest ```python block; else the longest untagged block that parses
    as Python; else the whole reply if it parses. Raises ValueError when there is none, and for a reply cut at an
    output cap (llm.refuse_cut: a truncated program is never run)."""
    llm.refuse_cut(text)
    tagged = [body for tag, body in blocks(text) if tag in PYTHON_TAGS and body.strip()]
    if not tagged:
        tagged = [body for tag, body in blocks(text) if not tag and body.strip() and _parses(body)]
    if tagged:
        return max(tagged, key=len).strip("\n") + "\n"
    try:
        return llm.extract_code(text)
    except ValueError:
        raise ValueError("The reply has no ```python block with the program.") from None


def json_block(text: str) -> dict:
    """The JSON object of a reply: the last ```json (or untagged) block holding an object; else the outermost
    {...} outside the code blocks. Raises ValueError with the parser's message when nothing parses."""
    errors = []
    for tag, body in reversed(blocks(text)):
        if tag not in ("json", "", "javascript", "js"):
            continue
        try:
            value = json.loads(body)
        except ValueError as error:
            if tag == "json":
                errors.append(f"the ```json block is not valid JSON ({error})")
            continue
        if isinstance(value, dict):
            return value
        if tag == "json":
            errors.append("the ```json block is not a JSON object")
    prose = text
    for tag, body in blocks(text):
        if tag in PYTHON_TAGS:
            prose = prose.replace(body, "")
    try:
        return llm.extract_json(prose)
    except ValueError:
        pass
    raise ValueError("; ".join(errors) or "The reply has no ```json block with a JSON object.")


def clip(text: str, limit: int) -> str:
    """At most about `limit` characters: the head and the tail with a marker for what was left out."""
    text = text or ""
    if len(text) <= limit:
        return text
    head = int(limit * 0.75)
    tail = limit - head
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-tail:]}"


def _shape(value) -> str:
    if isinstance(value, dict):
        return f"object with {len(value)} keys"
    if isinstance(value, list):
        return f"list of {len(value)}" + (f" {type(value[0]).__name__}" if value else "")
    return f"{type(value).__name__} = {str(value)[:40]}"


def public_stats(problem: Problem, chars: int = 2500) -> list[str]:
    """Structural summaries of the public instances (never raw data), with their time limits.
    fora.problem.instance_stats describes a large top-level object as a map and samples one key, so the
    top-level fields are listed as well when there are many of them."""
    out = []
    for case in problem.public:
        try:
            text = problems.instance_stats(case.path)
            data = json.loads(Path(case.path).read_text())
            if isinstance(data, dict) and len(data) > 12:
                text += "\nTop-level fields: " + "; ".join(f"{k}: {_shape(v)}" for k, v in data.items())
        except (OSError, ValueError) as error:
            text = f"{case.name}: unreadable ({type(error).__name__})"
        out.append(f"Instance {case.name} (time limit {case.time_limit} s):\n{clip(text, chars)}")
    return out
