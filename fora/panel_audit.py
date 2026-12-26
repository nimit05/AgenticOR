"""Offline replay of the December 26 scoring experiment, separate from search and promotion.

    python -m fora.panel_audit state/scoring-20261226 [--json]

Exit 0 if the medium confirmation passed its predeclared ranking test, 1 for a miss,
2 for incomplete or changed evidence. The first draw is diagnostic only.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from fora import config, evidence, feasibility, paired, problem, selection, transfer
from fora.types import ADV_VALIDATION, INFEASIBLE, OK, VALIDATION, Case, Report

PORTAL_GAP = Decimal("0.0004")
LOCAL_TIE = Decimal("0.0002")
PAIRS = 43
TARGET = 28
LOCK = config.ROOT / "benchmarks" / "scoring-20261226.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_cases(folder: Path, seen: set[str], materials: dict) -> dict[str, Case]:
    cases = {}
    for path in sorted(folder.glob("verify-*/*.json")):
        materials[str(path.relative_to(folder))] = digest(path)
        side = path.parent.name.removeprefix("verify-")
        for row in json.loads(path.read_text())["cases"]:
            case = Case.from_dict(row)
            name = f"{side}-{case.name}"
            if (name in cases or side not in config.SIDES or path.stem != case.kind
                    or case.kind not in (VALIDATION, ADV_VALIDATION) or selection.reference(case)[1]):
                raise ValueError(f"{folder}: duplicate or invalid case {name}")
            content = digest(Path(case.path))
            if content in seen:
                raise ValueError(f"{folder}: repeated input within or across draws")
            seen.add(content)
            materials[name] = [content, digest(Path(case.expected["witness"]))]
            cases[name] = replace(case, name=name)
    if not cases:
        raise ValueError(f"{folder}: no cases")
    return cases


def validate(report: Report, cases: dict[str, Case]) -> list[str]:
    """Missing rows invalidate the panel. An explicit checker timeout can be diagnosed separately."""
    if Counter(r.case for r in report.results) != Counter(cases.keys()):
        raise ValueError("missing, extra or duplicate result rows")
    missing = []
    for row in report.results:
        case = cases[row.case]
        if row.kind != case.kind or row.limit != case.time_limit:
            raise ValueError(f"{row.case}: mismatched kind or time limit")
        if not row.measured:
            missing.append(row.case)
            continue
        if ((row.status not in (OK, INFEASIBLE) and row.status not in selection.MISSING)
                or (row.status in (OK, INFEASIBLE) and not row.checked)
                or (row.ok and (row.objective is None or not math.isfinite(row.objective)))):
            raise ValueError(f"{row.case}: unexpected or unverified outcome")
        error = evidence.judged_output(row.to_dict())
        if error:
            raise ValueError(f"{row.case}: {error}")
    return missing


def compare(profiles: dict, portal: dict) -> tuple[dict, dict]:
    """Count every portal-distinct pair, including local ties. Never break ties by solver ID."""
    local = {sha: Decimal(str(p["matched_mean"])) for sha, p in profiles.items()}
    if local.keys() != portal.keys() or not local:
        raise ValueError("incomplete solver panel")
    band = {sha for sha, value in local.items() if max(local.values()) - value <= LOCAL_TIE}
    best = {sha for sha, value in portal.items() if value == max(portal.values())}
    top = "best" if band <= best else "mixed" if band & best else "miss"
    pairs = {}
    no_lead = 0
    for a, b in itertools.combinations(portal, 2):
        if abs(portal[a] - portal[b]) < PORTAL_GAP:
            continue
        winner, other = (a, b) if portal[a] > portal[b] else (b, a)
        gap = local[winner] - local[other]
        pairs[winner, other] = "tied" if abs(gap) <= LOCAL_TIE else "right" if gap > 0 else "wrong"
        # A weighted mean of case differences cannot exceed the best individual difference.
        mine, theirs = profiles[winner]["per_case"], profiles[other]["per_case"]
        no_lead += all(mine[n]["matched"] - theirs[n]["matched"] <= float(LOCAL_TIE) for n in mine)
    counts = Counter(pairs.values())
    return ({k: counts[k] for k in ("right", "tied", "wrong")} | {"top": top, "no_lead": no_lead,
            "distinguishing": transfer.signal(profiles, float(LOCAL_TIE))["distinguishing_cases"]}, pairs)


def panel(folder: Path, sources: list[str], seen: set[str], policy) -> tuple[dict, str]:
    """Compute production one-pass scores before consulting the portal outcomes."""
    materials = {}
    cases = load_cases(folder, seen, materials)
    ids = {sha[:12]: sha for sha in sources}
    paths = {p.stem: p for p in (folder / "results").glob("*.json")}
    if len(ids) != len(sources) or ids.keys() != paths.keys():
        raise ValueError(f"{folder}: missing, extra or ambiguous solver IDs")
    reports, missing = {}, []
    for prefix, path in paths.items():
        materials[str(path.relative_to(folder))] = digest(path)
        report = Report.from_dict(json.loads(path.read_text()))
        missing.extend(validate(report, cases))
        reports[ids[prefix]] = report
    # Exclude the entire input for everyone in a diagnostic. Such a draw cannot pass confirmation.
    excluded = set(missing)
    valid = feasibility.advise([c for c in cases.values() if c.name not in excluded])
    plan = selection.plan(valid, policy)
    if plan["hold"] or plan["excluded"]:
        raise ValueError(f"{folder}: insufficient witnessed cases")
    direction = problem.load(config.ROOT / "data" / "problems" / folder.name).direction
    profiles = {}
    for sha, report in reports.items():
        kept = Report([r for r in report.results if r.case not in excluded])
        profiles[sha] = selection.profile([kept], valid, plan, direction, policy)
    transfer.attach(profiles, direction)
    if any(p.get("matched_mean") is None or len(p["per_case"]) != len(valid) for p in profiles.values()):
        raise ValueError(f"{folder}: incomplete matched scores")
    fingerprint = hashlib.sha256(json.dumps(materials, sort_keys=True).encode()).hexdigest()
    return ({"profiles": profiles, "cases": len(cases), "used": len(valid), "unmeasured": len(missing),
             "rows": len(cases) * len(reports)}, fingerprint)


def verdict(counts: dict) -> str:
    if counts["unmeasured"] or sum(counts[k] for k in ("right", "tied", "wrong")) != PAIRS:
        return "incomplete"
    return "pass" if counts["right"] >= TARGET else "fail"


def audit(root: Path) -> dict:
    lock = json.loads(LOCK.read_text())
    if digest(root / "portal.json") != lock["portal_sha256"]:
        raise ValueError("portal cohort changed")
    labels = json.loads((root / "portal.json").read_text(), parse_float=Decimal)
    if labels.keys() != lock["problems"].keys():
        raise ValueError("problem set changed")
    policy = paired.promotion_policy(config.load(), matched_pilot=True)
    seen = {slug: set() for slug in labels}
    result, outcomes = {}, {}
    for draw in ("out", "out-mid"):
        problems, outcomes[draw] = {}, {}
        for slug, records in lock["problems"].items():
            sources = records["sources"]
            row, actual = panel(root / draw / slug, sources, seen[slug], policy)
            if actual != records[draw]:
                raise ValueError(f"{draw}/{slug}: archived inputs, witnesses or reports changed")
            portal = {sha: labels[slug][sha[:12]] for sha in sources}
            if len(portal) != len(labels[slug]):
                raise ValueError(f"{slug}: incomplete portal cohort")
            stats, pairs = compare(row.pop("profiles"), portal)
            problems[slug] = row | stats
            outcomes[draw].update({(slug, *key): value for key, value in pairs.items()})
        if len(outcomes[draw]) != PAIRS:
            raise ValueError("the 43 predeclared comparisons were not all evaluated")
        totals = {k: sum(p[k] for p in problems.values()) for k in
                  ("right", "tied", "wrong", "cases", "used", "unmeasured", "rows", "no_lead", "distinguishing")}
        result[draw] = {"problems": problems, "totals": totals, "top": dict(Counter(p["top"] for p in problems.values()))}
    first, second = outcomes["out"], outcomes["out-mid"]
    result["changes"] = dict(Counter(f"{first[k]} to {second[k]}" for k in first))
    result["confirmation"] = verdict(result["out-mid"]["totals"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = audit(args.root)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
        parser.error(f"Cannot verify panel: {error}")
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for draw in ("out", "out-mid"):
            print(f"\n{draw}                 right   tied  wrong   usable/drawn   top band")
            for name, row in list(result[draw]["problems"].items()) + [("All", result[draw]["totals"])]:
                print(f"{name:22} {row['right']:5} {row['tied']:6} {row['wrong']:6} "
                      f"{row['used']:8}/{row['cases']:<6} {row.get('top', '')}")
            if result[draw]["totals"]["unmeasured"]:
                print("Diagnostic only. Unmeasured inputs were excluded for all solvers.")
        print(f"\nConfirmation {result['confirmation'].upper()} (requires {TARGET}/{PAIRS} right, ties included).")
    return {"pass": 0, "fail": 1, "incomplete": 2}[result["confirmation"]]


if __name__ == "__main__":
    raise SystemExit(main())
