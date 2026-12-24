"""The combined mode: one problem, one coordinator, both models on one portfolio (docs/COMBINED.md).

    starter/.venv/bin/python -m fora.run --combined [SLUG ...]

A combined run is the paired run's frozen, budgeted run (fora.paired) whose two author tracks are replaced by ONE team
folder (TEAM) and two isolated verifier folders (VERIFIERS, one A5 session per model family). Either model may extend a
solver the other wrote; every accepted change has one writer and is reviewed by the opposite family (fora.changes).
With [combined] enabled = false (the default) nothing here applies and a paired run is unchanged: the pilot's control.

This module holds the mode's settings, names and experiment identity only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields

from fora import config

VERSION = 1  # part of the experiment id: raise it when the mode's rules change
TEAM = "team"  # <run>/team/: the one development folder (the place of a paired run's track folder)
VERIFIERS = {side: f"verify-{side}" for side in config.SIDES}  # <run>/verify-opus/, <run>/verify-gpt/
A2_POOLS = {"build": 12, "alternative": 8, "integrate": 8, "flexible": 4}  # A2's development calls by purpose


def opposite(side: str) -> str:
    """The other model side: the reviewer of what `side` wrote."""
    if side not in config.SIDES:
        raise ValueError(f"unknown side {side!r}")
    return next(s for s in config.SIDES if s != side)


@dataclass(frozen=True)
class Policy:
    """fora.toml [combined], resolved and validated. Bound to a run by the frozen protocol's configuration."""

    enabled: bool = False
    a2_pools: dict = field(default_factory=lambda: dict(A2_POOLS))
    nominees: int = 4
    search_phases: int = 2
    stall_repeats: int = 2
    pending_reviews: int = 2
    coverage_first: bool = True
    third_reviewer: str = ""

    def __post_init__(self):
        for name in ("enabled", "coverage_first"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"[combined] {name} must be true or false")
        for name in ("nominees", "search_phases", "stall_repeats", "pending_reviews"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"[combined] {name} must be an integer of at least 1")
        pools = self.a2_pools
        if not isinstance(pools, dict) or set(pools) != set(A2_POOLS) or any(
                isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in pools.values()) or not pools["build"]:
            raise ValueError(f"[combined] a2_pools must give a call count to each of {list(A2_POOLS)}, at least 1 to build")
        if not isinstance(self.third_reviewer, str):
            raise ValueError("[combined] third_reviewer must be a model id, or empty")

    @property
    def a2_calls(self) -> int:
        return sum(self.a2_pools.values())


def policy(settings) -> Policy:
    """The run's policy. An unknown key is refused: a misspelt setting never silently keeps its default."""
    found = dict((settings.extra.get("sections") or {}).get("combined") or {})
    unknown = sorted(set(found) - {f.name for f in fields(Policy)})
    if unknown:
        raise ValueError(f"[combined] unknown setting(s) {unknown}")
    result = Policy(**found)
    authors = {config.family(m) for m in config.paired_pair(settings.paired).values()}
    if result.third_reviewer and config.family(result.third_reviewer) in authors:
        raise ValueError("[combined] third_reviewer must belong to neither author family")
    return result


def enabled(settings) -> bool:
    return policy(settings).enabled


def experiment(settings) -> dict:
    """The experiment a run belongs to: the paired one, or with the mode on the same pinned pair under an id of its own
    that binds the policy, so a combined result is never taken for a paired one."""
    paired = config.paired_experiment(settings.paired)
    found = policy(settings)
    if not found.enabled:
        return paired
    body = json.dumps({"pair": paired["pair"], "version": VERSION, "policy": asdict(found)}, sort_keys=True)
    return {"pair": paired["pair"], "tracks": {}, "mode": "combined",
            "id": "team-" + hashlib.sha256(body.encode()).hexdigest()[:12]}
