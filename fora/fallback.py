"""The guaranteed solver chain (the user's decision 3): no problem ever ends unresolved, and no problem is ever
missing from a submission package. Standard library only. Generic: nothing here names a problem.

The chain, in order (docs/ARCHITECTURE.md, "Always a solver"):

  1. Normal: the registry's eligible incumbent, or the winner of a comparison that passed C5 and was published.
  2. Nothing eligible: the best AVAILABLE solver, ranked by these criteria in order (rank()):
       1. passes every public case, natively and in Docker (Docker unknown ranks below a Docker pass, above a
          failure; among solvers failing a public case, fewer failed public cases first);
       2. fewest blocking feasibility failures (known-feasible cases: witnessed, regression, the registry's
          regression suite);
       3. score Q on the ordinary-validation and adversarial-validation suites (0.70 V + 0.30 A, as fora.selection),
          then the worst scored case and the runtime margin.
     It is designated in the registry (fora.registry.set_fallback) with tier "fallback" when it passes every public
     case (natively, and not failing in Docker), with its unresolved failures listed, and flagged in the manifest of
     every package that carries it. Suspended hashes take part: suspension removes a hash from eligibility and from
     normal ranking; the fallback tier only makes sure something is always submitted.
  3. No solver exists, or none passes the public cases: the coordinator keeps working until its deadline, within a
     reserved window ([fallback] reserve_minutes): an earlier eligible release (rechecked rollback), A2's simple
     constraint-respecting feasible construction from the reviewed formulation (a2.construct, feasibility-first
     contract; repaired with the failing public cases as feedback), and any repaired candidate.
  4. Last resort: the best candidate even though a public case fails, designated with tier "last-resort" and
     flagged loudly. Something is always submitted: a missing answer scores 0 for certain.

The submission builder (fora.submission) follows the same chain from the registry's records alone: incumbent, else
the designation, else rank_records() over every record of the problem (any key), and flags every non-incumbent entry.
"""

from __future__ import annotations

from fora.types import PUBLIC, REGRESSION, Case, Report

FALLBACK, LAST_RESORT = "fallback", "last-resort"
TIERS = (FALLBACK, LAST_RESORT)


def _measured(row) -> bool:
    from fora import selection

    return selection.measured(row)


def row_of(name: str, runs: list[Report], cases: list[Case], *, direction: str, profile: dict | None = None,
           known_feasible: set[str] = frozenset(), sealed: set[str] = frozenset(), docker: bool | None = None,
           sha256: str | None = None) -> dict:
    """One contender's fallback evidence from measured runs on `cases` (any kinds). `docker`: True when its public
    cases passed in the official image, False when one failed there, None when not replayed."""
    from fora import selection

    by_case = selection.rows_by_case(runs)
    meta = {c.name: c for c in cases}
    public = [c.name for c in cases if c.kind == PUBLIC]
    failed_public = sorted(n for n in public if any(_measured(r) and not r.ok for r in by_case.get(n, [])))
    unmeasured_public = sorted(n for n in public if n not in failed_public
                               and not any(_measured(r) for r in by_case.get(n, [])))
    required = (selection.required_feasible(cases) | set(known_feasible)) - set(public)
    blocking = set(selection.feasibility_failures(runs, cases, known_feasible=required, direction=direction))
    blocking |= {n for n, rows in by_case.items() if n in required and any(_measured(r) and not r.ok for r in rows)}
    blocking = sorted(blocking)
    profile = profile or {}
    out = {"name": name, "sha256": sha256, "public": len(public), "public_native": bool(public) and not failed_public
           and not unmeasured_public, "public_docker": docker, "public_failed": failed_public,
           "public_unmeasured": unmeasured_public, "blocking": selection.alias(blocking, set(sealed)),
           "blocking_count": len(blocking),
           "blocking_regression": sum(1 for n in blocking if (meta.get(n) and meta[n].kind == REGRESSION)),
           "Q": profile.get("Q") if profile.get("weights_applied") else None, "V": profile.get("V"),
           "A": profile.get("A"), "worst": profile.get("worst"), "margin": profile.get("margin")}
    out["tier"] = tier_of(out)
    out["unresolved"] = unresolved(out)
    return out


def tier_of(row: dict) -> str:
    """"fallback" when every public case passes natively and Docker did not fail them; else "last-resort"."""
    return FALLBACK if row.get("public_native") and row.get("public_docker") is not False else LAST_RESORT


def sort_key(row: dict) -> tuple:
    """Larger is better: criterion 1 (public natively and in Docker), 2 (fewest blocking failures), 3 (Q)."""
    native = bool(row.get("public_native"))
    docker = row.get("public_docker")
    public = 2 if native and docker is True else 1 if native and docker is None else 0
    q = row.get("Q")
    return (public, -len(row.get("public_failed") or []), -int(row.get("blocking_count") or 0),
            float(q) if isinstance(q, (int, float)) else -1.0, float(row.get("worst") or 0.0),
            float(row.get("margin") or 0.0))


def rank(rows: list[dict]) -> list[dict]:
    """Rows best first, each with its "tier", "unresolved" failures and "fallback_rank" (1 = chosen)."""
    ordered = sorted(rows, key=sort_key, reverse=True)
    out = []
    for k, row in enumerate(ordered, 1):
        row = dict(row)
        row["tier"] = tier_of(row)
        row["unresolved"] = unresolved(row)
        row["fallback_rank"] = k
        out.append(row)
    return out


def unresolved(row: dict) -> list[str]:
    """The failures a fallback carries, for the registry and the manifest."""
    out = []
    if row.get("public_failed"):
        out.append(f"fails public case(s) {row['public_failed']}")
    if row.get("public_unmeasured"):
        out.append(f"public case(s) not measured {row['public_unmeasured']}")
    if row.get("public_docker") is False:
        out.append("fails a public case in the official Docker image")
    elif row.get("public_docker") is None:
        out.append("no Docker replay of its public cases")
    if row.get("blocking_count"):
        out.append(f"{row['blocking_count']} blocking feasibility failure(s): {row.get('blocking')}")
    for item in row.get("notes") or []:
        out.append(str(item))
    return out


def from_decision(decision: dict, cases: list[Case], *, direction: str, known_feasible: set[str] = frozenset(),
                  sealed: set[str] = frozenset(), shas: dict[str, str] | None = None) -> list[dict]:
    """The fallback ranking of a fora.selection.head_to_head decision's contenders (every one that ran, a suspended
    incumbent included)."""
    runs, profiles = decision.get("runs") or {}, decision.get("profiles") or {}
    rows = [row_of(n, runs[n], cases, direction=direction, profile=profiles.get(n), known_feasible=known_feasible,
                   sealed=sealed, sha256=(shas or {}).get(n)) for n in runs]
    return rank(rows)


# ------------------------------------------------------------------------------- the registry's own evidence


def _json(path) -> dict:
    import json
    from pathlib import Path

    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def record_row(settings, key: dict, sha: str) -> dict:
    """A recorded hash's fallback evidence from what the registry kept (no run): its C5 record's public results and
    Docker status, its recorded defects and attachments (suspension, post-release checks), the selection scores."""
    from fora import registry

    entry = registry.record(settings, key, sha) or {}
    folder = registry.record_dir(settings, key, sha)
    c5 = _json(folder / "evidence" / "release.json")
    docker = (c5.get("docker") or {}).get("status") or _json(folder / "evidence" / "docker.json").get("status")
    public = c5.get("public") if isinstance(c5.get("public"), dict) else {}
    failed = sorted(n for n, v in public.items() if not isinstance(v, (int, float)) or isinstance(v, bool))
    view = registry.view(settings, key)
    defects = list(entry.get("defects") or []) + [f"failed restored regression case {f['name']}"
                                                  for f in registry.failures(settings, key, sha)]
    blocking = len(defects) + (1 if sha in view["suspended"] else 0)
    scores = ((entry.get("info") or {}).get("scores") or {}).get("selection") or {}
    row = {"name": sha[:12], "sha256": sha, "public": len(public), "public_native": bool(public) and not failed,
           "public_docker": True if docker == "pass" else False if docker in ("fail", "failed", "block") else None,
           "public_failed": failed, "public_unmeasured": [] if public else ["(no recorded public run)"],
           "blocking": [str(d)[:200] for d in defects]
           + ([f"suspended: {view['suspended'][sha].get('why')}"] if sha in view["suspended"] else []),
           "blocking_count": blocking, "Q": scores.get("Q") if isinstance(scores, dict) else None,
           "worst": (scores or {}).get("worst"), "margin": (scores or {}).get("margin"),
           "notes": ["ranked from recorded evidence only (no fresh run)"]}
    row["tier"] = tier_of(row)
    row["unresolved"] = unresolved(row)
    return row


def rank_records(settings, key: dict) -> list[dict]:
    """Every record of a key ranked by the fallback criteria from recorded evidence (best first)."""
    from fora import registry

    return rank([record_row(settings, key, sha) for sha in registry.records(settings, key)])


def designate(settings, key: dict, row: dict, *, why: str, actor: str = "coordinator") -> dict:
    """Make a ranked row the registry's fallback (its bytes must be recorded)."""
    from fora import registry

    return registry.set_fallback(settings, key, row["sha256"], tier=row.get("tier") or tier_of(row), why=why,
                                 unresolved=list(row.get("unresolved") or unresolved(row)),
                                 rank={k: row.get(k) for k in ("name", "fallback_rank", "public_native", "public_docker",
                                                               "public_failed", "blocking_count", "Q", "worst",
                                                               "margin")},
                                 actor=actor)

