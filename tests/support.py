"""Shared offline test helpers. Owner: lead.

    from tests.support import algo_python, toy_problem, make_ctx, Script
"""

import json
import tempfile
from pathlib import Path

from fora import config, llm, problem
from fora.types import Budget, Context

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def algo_python() -> str:
    """The algorithm environment's interpreter (built by the starter from the image lock)."""
    found = sorted((ROOT / ".envs").glob("python-3.14-*/venv/bin/python"))
    if not found:
        raise RuntimeError("Build the algorithm environment first (see README)")
    return str(found[0])


def toy_problem():
    """A 0/1 knapsack fixture (maximize), with a checker that follows the published checkers' CLI."""
    return problem.load(FIXTURES / "problems" / "toyknap")


# Evidence and review reuse (fora.evidence, [repair] reuse_*) are off in tests unless a test turns them on: the
# coordinator harness's fake engine decides outcomes by case NAME, while reuse keys on content and bytes.
REUSE_OFF = {"reuse_evidence": False, "reuse_reviews": False}


def make_ctx(responder=None, *, calls=None, tmp: Path | None = None, overrides: dict | None = None) -> Context:
    """A Context on a temporary run folder with a fake model (llm.set_responder) and no literature search."""
    run_dir = Path(tmp or tempfile.mkdtemp(prefix="fora-test-"))
    repair = REUSE_OFF | dict((overrides or {}).get("repair") or {})
    settings = config.load(overrides={"run": {"literature": False, "docker": False}} | (overrides or {})
                           | {"repair": repair})
    llm.set_responder(responder)
    budget = Budget(calls if calls is not None else {r: 100 for r in config.ROLES})
    return Context(run_dir=run_dir, settings=settings, python=algo_python(), budget=budget, log=lambda m: None)


class Script:
    """A fake model: a list of replies per role prefix, consumed in order. Records every request.

        fake = Script({"a1": [json_reply], "a2": [code_reply, fixed_reply]})
        ctx = make_ctx(fake)
    """

    def __init__(self, replies: dict[str, list[str]]):
        self.replies = {k: list(v) for k, v in replies.items()}
        self.requests: list[tuple[str, list[dict], str]] = []

    def __call__(self, role: str, messages: list[dict], model: str) -> str:
        self.requests.append((role, messages, model))
        for key in sorted(self.replies, key=len, reverse=True):  # most specific prefix first
            if role.startswith(key) and self.replies[key]:
                return self.replies[key].pop(0)
        raise AssertionError(f"Script has no reply left for role {role!r}")


def fenced(code: str) -> str:
    return f"```python\n{code}\n```"


def as_json(obj) -> str:
    return "```json\n" + json.dumps(obj) + "\n```"
