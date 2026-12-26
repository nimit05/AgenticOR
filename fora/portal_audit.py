"""Read-only comparison of completed decisions and a separately supplied testing cohort.

Run from the project root with python -m fora.portal_audit runs/SLUG/RUN. No agent, selector,
registry writer or submission path imports this module. Only aggregate observations are printed.
"""
from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path

from fora import evidence, selection, transfer
from fora.types import Report, RunResult


def observations(root: Path, slug: str, key_id: str) -> dict:
    """One explicitly supplied cohort per problem. Never match by name, date or short hash."""
    path = root / "benchmarks/portal.json"
    if not path.is_file():
        return {}
    cohort = json.loads(path.read_text()).get(slug)
    if not cohort or cohort.get("key_id") != key_id:
        return {}
    scores, labels = {}, {}
    if not isinstance(cohort.get("cohort"), str) or not cohort["cohort"].strip():
        raise ValueError("Portal comparison requires a named cohort")
    for row in cohort["records"]:
        sha, value = row["sha256"], row["score"]
        if (not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha)
                or sha in scores or type(value) not in (int, float)
                or not 0 <= value <= 2):
            raise ValueError(f"Invalid or duplicated portal evidence for {slug}")
        scores[sha] = value
        labels[sha] = row.get("label", sha)
    return {"cohort": cohort["cohort"], "scores": scores, "labels": labels}


def agreement(scores: dict, portal: dict, metric: str) -> dict:
    """Use only exact bytes in both datasets. A tie is inconclusive. Never break one by file order."""
    rows = [(sha, scores[sha][metric], value) for sha, value in portal.get("scores", {}).items()
            if sha in scores and scores[sha].get(metric) is not None and not scores[sha].get("unmeasured")]
    pairs = [(a, b) for a, b in combinations(rows, 2) if a[1] != b[1] and a[2] != b[2]]
    agree = sum((a[1] > b[1]) == (a[2] > b[2]) for a, b in pairs)

    def winners(index):
        return sorted(r[0] for r in rows if r[index] == max(s[index] for s in rows))

    return {"observations": len(rows), "pairs": len(pairs), "agree": agree,
            "ties": len(rows) * (len(rows) - 1) // 2 - len(pairs),
            "local_best": winners(1), "portal_best": winners(2),
            "disagreement": bool(pairs and agree != len(pairs))}


def replay(run: Path, decision: dict, problem: dict) -> dict:
    """Recover historical one-pass fallback measurements only if the entire matrix verifies.

    An old decision contains the 16-character file hash. Also require identical full input hashes,
    limits and evaluator settings across contenders, and reproduce every recorded legacy Q.
    """
    refs, scores = decision["references"], decision["scores"]
    if decision["kind"] != "fallback" or not refs or not scores:
        raise ValueError("Need a scored fallback decision")
    cases = {c["name"]: c for c in decision["cases"] if c["name"] in refs}
    origin = f"{run.parent.name}/{run.name}/final"
    rows, signatures = {sha: {} for sha in scores}, {}
    for path in (run.parent / evidence.FOLDER).glob("*/*.json"):
        if ".stale-" in path.name:
            continue
        data = json.loads(path.read_text())
        name, material = data.get("case"), data.get("material", {})
        sha = material.get("source")
        if name not in cases or sha not in scores or data["origin"].get("run") != origin or (
                data["origin"].get("label") != "fallback-fallback"):
            continue
        row, case = data["row"], cases[name]
        spec = {k: v for k, v in material.items() if k != "source"}
        if (data["seal"] != evidence._seal(data) or data["key"] != evidence._digest(material)
                or data["key"] != path.stem or data["version"] != evidence.EVIDENCE_VERSION
                or row["status"] not in evidence.REUSABLE or evidence.judged_output(row) or not row.get("checked")
                or name in rows[sha] or material["checker"] != problem["checker"] or material["seed"] is not None
                or row["case"] != name or row["kind"] != case["kind"] or row["limit"] != material["time_limit"]
                or not case.get("hash") or not material["input"].startswith(case["hash"])
                or signatures.setdefault(name, spec) != spec):
            raise ValueError("Inconsistent or unverifiable archived observations")
        rows[sha][name] = RunResult(**row)
    policy = selection.Policy(matched=True, weights=decision["settings"]["weights"])
    plan = {"references": refs, "scored": list(refs), "groups": {n: c["group"] for n, c in cases.items()}}
    profiles = {}
    for sha, observations in rows.items():
        if observations.keys() != refs.keys():
            raise ValueError("Incomplete archived matrix")
        report = Report(list(observations.values()))
        profile = selection.profile([report], [], plan, problem["direction"], policy)
        if profile["Q"] != scores[sha]["Q"] or profile["unmeasured"]:
            raise ValueError("Archived measurements do not reproduce every recorded Q")
        profiles[sha] = profile
    transfer.attach(profiles, problem["direction"])
    return {sha: scores[sha] | {"matched_mean": p["matched_mean"]} for sha, p in profiles.items()}


def audit(run: Path, *, root: Path, reconstruct=False) -> dict:
    problem = json.loads((run / "protocol.json").read_text())["problem"]
    if problem["slug"] != run.parent.name:
        raise ValueError("Run directory and protocol disagree")
    portal = observations(root, problem["slug"], problem["key_id"])
    if not portal:
        raise ValueError("No testing cohort for this exact problem, checker and environment")
    decisions = json.loads((run / "final/state.json").read_text())["decisions"]
    result = []
    for decision in decisions:
        scores = decision.get("scores", {})
        shared = portal["scores"].keys() & scores.keys()
        if len(shared) < 2:
            continue
        saved = {k: decision.get(k) for k in ("id", "kind", "outcome", "winner")}
        if reconstruct and decision["kind"] == "fallback" and not any("matched_mean" in s for s in scores.values()):
            scores = replay(run, decision, problem)
            saved["replayed_rows"] = len(scores) * len(decision["references"])
        result.append(saved | {"agreements": {k: agreement(scores, portal, k) for k in ("Q", "matched_mean")},
                               "scores": {s: {"Q": scores[s].get("Q"), "matched_mean": scores[s].get("matched_mean"),
                                              "portal": portal["scores"][s]} for s in sorted(shared)}})
    best = max(portal["scores"].values(), default=None)
    leaders = [{"sha256": sha, "score": best, "label": portal["labels"][sha]}
               for sha, q in portal["scores"].items() if q == best]
    disagreement = any(metric["disagreement"] for item in result for metric in item["agreements"].values())
    return {"cohort": portal["cohort"], "problem": problem["slug"], "run": run.name,
            "best_observed_portal": leaders, "ranking_disagreement": disagreement if result else None,
            "comparisons": result,
            "use": "Retrospective only. Local qualification and private performance are different questions."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--replay", action="store_true", help="Verify and reconstruct old fallback measurements")
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.run, root=Path(__file__).resolve().parents[1], reconstruct=args.replay), indent=2))
    except (KeyError, ValueError, OSError) as error:
        parser.error(str(error))
