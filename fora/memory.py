"""Research memory (architecture section 8). Owner: INFRA agent.

Append-only JSONL stores under <state>/memory/<kind>.jsonl, shared across problems and processes
(file locks). A5's unseen tests and private notes live in a separate store (<state>/memory_private/),
returned only when private=True.

Kinds: literature (sources, variant assumptions, evidence quality), algorithms (successful components,
dependencies, resource profiles, instance types), mathematics (formulations, proofs, mappings,
assumptions; conjectures flagged), failures (reduced counterexamples, failed methods, root causes,
regression tests), experiments (parents, prompts, settings, seeds, results, promotion reasons).
"""

from pathlib import Path

KINDS = ("literature", "algorithms", "mathematics", "failures", "experiments")


class Memory:
    def __init__(self, root: Path):
        raise NotImplementedError

    def add(self, kind: str, record: dict, *, problem: str | None = None, private: bool = False) -> str:
        """Store a record (adds id, time, problem). Returns its id."""
        raise NotImplementedError

    def query(self, kind: str, *, text: str | None = None, problem: str | None = None,
              exclude_problem: str | None = None, limit: int = 10, private: bool = False) -> list[dict]:
        """Most relevant records: keyword overlap with `text`, newest first on ties."""
        raise NotImplementedError

    def digest(self, text: str, *, exclude_problem: str | None = None, limit: int = 8) -> str:
        """A short prompt-ready summary of relevant non-private records across kinds (for A1 at the start
        of a new problem). Conjectures are labelled as such."""
        raise NotImplementedError
