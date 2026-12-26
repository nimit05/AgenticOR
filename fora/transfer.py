"""Quality evidence for combined comparisons. Only aggregate outcomes may leave the evaluator.

V and Q have fixed references and still govern promotion. For ordering qualified contenders, compute a
second statistic on the same matched attempts. Each scored instance gets one vote against the strongest
checker-accepted objective observed on it, including its witness. This removes saturation at twice a weak
witness. This statistic is specific to a comparison and cannot be compared across runs.
"""
from __future__ import annotations

import math

from fora.types import better, score


def attach(profiles: dict, direction: str) -> None:
    """Attach matched means. Never count missing observations as successes."""
    refs = {}
    for prof in profiles.values():
        complete = all(e.get("runs") and not e.get("unmeasured") for e in prof["per_case"].values())
        for name, entry in prof["per_case"].items():
            refs.setdefault(name, entry["reference"])
            if complete and entry.get("ok"):
                for value in entry["objectives"]:
                    if value is not None and math.isfinite(value) and better(value, refs[name], direction):
                        refs[name] = value
    for prof in profiles.values():
        prof["matched_mean"] = None
        values = []
        for case, entry in prof["per_case"].items():
            # Failing observations have a zero in scores. Preserve it even if the checker left an objective.
            if not entry.get("runs") or entry.get("unmeasured"):
                continue
            ratios = [score(v, refs[case], direction) if ok and v is not None and math.isfinite(v) else 0.0
                      for v, ok in zip(entry["objectives"], entry["valid"])]
            entry["matched"] = sum(ratios) / len(ratios)
            values.append(entry["matched"])
        if refs and len(values) == len(refs):
            prof["matched_mean"] = round(sum(values) / len(values), 8)


def signal(profiles: dict, tolerance: float) -> dict:
    """Count discriminatory cases without disclosing inputs, witnesses, or per-case scores."""
    rows = [p["per_case"] for p in profiles.values() if p.get("matched_mean") is not None]
    common = set.intersection(*(set(r) for r in rows)) if len(rows) >= 2 else set()
    differences = 0
    for name in common:
        values = [r[name]["matched"] for r in rows]
        differences += max(values) - min(values) > tolerance
    return {"scope": "local validation only", "complete_programs": len(rows), "cases": len(common),
            "distinguishing_cases": differences, "ties": len(common) - differences,
            "status": "insufficient" if not common else "flat" if differences == 0 else "measured"}
