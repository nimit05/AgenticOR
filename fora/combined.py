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
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from fora import config

VERSION = 7  # cross-architecture research priorities, journal review and advisory A6 provenance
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
    independent: bool = True
    continuity: bool = True
    iterative_search: bool = True
    baseline_fraction: float = 0.55
    recovery_trials: int = 6
    implementation_review: bool = True
    extremes: str = "advisory"  # what a failure on an extreme case does (fora.feasibility.extreme): "advisory" | "block"
    drop_tolerance: float = 0.01  # the largest loss on one scored case that is still noise
    round_ends_at: float = 0.0
    third_reviewer: str = ""

    def __post_init__(self):
        for name in ("enabled", "coverage_first", "independent", "continuity", "implementation_review", "iterative_search"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"[combined] {name} must be true or false")
        if type(self.baseline_fraction) not in (int, float) or not 0 < self.baseline_fraction <= 1:
            raise ValueError("[combined] baseline_fraction must be in (0, 1]")
        if self.extremes not in ("advisory", "block"):
            raise ValueError('[combined] extremes must be "advisory" or "block"')
        if type(self.drop_tolerance) not in (int, float) or not 0 <= self.drop_tolerance < 1:
            raise ValueError("[combined] drop_tolerance must be in [0, 1)")
        for name in ("nominees", "search_phases", "stall_repeats", "pending_reviews", "recovery_trials"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"[combined] {name} must be an integer of at least 1")
        ends = self.round_ends_at
        if isinstance(ends, bool) or not isinstance(ends, (int, float)) or not math.isfinite(ends) or ends < 0:
            raise ValueError("[combined] round_ends_at must be a Unix time, or 0 for a round without a deadline")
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


def author_policy(settings) -> Policy | None:
    """Author prompts are also used by standalone workers without a combined section."""
    if not ((getattr(settings, "extra", None) or {}).get("sections") or {}).get("combined"):
        return None
    found = policy(settings)
    return found if found.enabled else None


def advisory(settings) -> bool:
    """Do extreme cases only advise in this run (fora.feasibility.advise)?"""
    found = author_policy(settings)
    return bool(found and found.extremes == "advisory")


def discovery(settings) -> bool:
    found = author_policy(settings)
    return bool(found and found.independent)


def models(paired: dict, name: str) -> dict[str, list[str]]:
    """Role -> model list of one folder of a combined run (fora.config.load). In the team folder every role is
    unassigned: a job's context names its models (fora.tasks.Cast), and a call made outside a job fails
    (config.Unassigned) instead of falling to one side. In a verifier folder A5 is that side's pinned model, the audit
    of its tests the opposite one's, and nothing else has a model."""
    none = {role: [] for role in (*config.AUTHOR_ROLES, "a5", "audit")}
    if name == TEAM:
        return none
    side = next((s for s, folder in VERIFIERS.items() if folder == name), None)
    if side is None:
        raise ValueError(f"{name!r} is no folder of a combined run ({[TEAM, *VERIFIERS.values()]})")
    pair = config.paired_pair(paired)
    return none | {"a5": [pair[side]], "audit": [pair[opposite(side)]]}


def kit_folders(run_dir: Path) -> tuple[Path, ...]:
    """Whose A5 kits judge a combined run's answers when no checker is published (Context.kit_runs): both verifier
    folders, so a result needs two agreeing verifiers. The team folder holds no kit."""
    return tuple(Path(run_dir) / folder for folder in VERIFIERS.values())


def experiment(settings) -> dict:
    """The experiment a run belongs to: the paired one, or with the mode on the same pinned pair under an id of its own
    that binds the policy, so a combined result is never taken for a paired one. When its round ends is no rule of the
    experiment (each run's frozen protocol binds it)."""
    paired = config.paired_experiment(settings.paired)
    found = policy(settings)
    if not found.enabled:
        return paired
    rules = {k: v for k, v in asdict(found).items() if k != "round_ends_at"}
    body = json.dumps({"pair": paired["pair"], "version": VERSION, "policy": rules}, sort_keys=True)
    return {"pair": paired["pair"], "tracks": {}, "mode": "combined",
            "id": "team-" + hashlib.sha256(body.encode()).hexdigest()[:12]}
