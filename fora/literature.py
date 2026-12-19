"""Scholarly search for A1: OpenAlex, Semantic Scholar, arXiv. Standard library only. Owner: INFRA agent.

Only queries about the public problem leave the machine. Generic User-Agent; no personal details.
Failures of one service never fail the search.
"""


def search(queries: list[str], *, per_query: int = 5, timeout: float = 20, log=print) -> list[dict]:
    """Deduplicated results: {"title", "year", "venue", "authors", "abstract" (<= 1200 chars), "url",
    "citations", "source"}; most cited first."""
    raise NotImplementedError


def digest(results: list[dict], limit: int = 25) -> str:
    """Prompt-ready list of the results."""
    raise NotImplementedError
