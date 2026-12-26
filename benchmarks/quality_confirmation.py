"""Freeze, measure and audit a fresh, one-pass confirmation. No pilot launch or promotion."""
import argparse
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path

from benchmarks.quality_draw import NEW, OLD, PANEL, PROBLEMS, PYTHON, ROOT
from fora import config, engine, paired, panel_audit as audit, problem
from fora.types import ADV_VALIDATION, VALIDATION

FROZEN = NEW / "frozen.json"
REFERENCE = ROOT / "benchmarks/quality-20261227.json"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def inputs(folder):
    return [Path(c["path"]) for f in folder.glob("verify-*/*.json") for c in json.loads(f.read_text())["cases"]]


def find_sources():
    found = {}
    for pattern in ("AgenticOR*/submissions/*/algorithms/*/solve.py", "AgenticOR*/algorithms/*/solve.py",
                    "AgenticOR*/runs/*/algorithms/*/solve.py"):
        for p in ROOT.parent.glob(pattern):
            found[p.parent.name, audit.digest(p)] = p
    for slug in PROBLEMS:
        for p in [*(OLD / "registry" / slug).glob("*/records/*/solve.py"), ROOT/"benchmarks/champions"/slug/"solve.py"]:
            found[slug, audit.digest(p)] = p
    return found


def evidence(slug):
    folder = PANEL / slug
    p = problem.load(ROOT / "data/problems" / slug)
    hashes = {"checker": audit.digest(Path(p.checker))}
    seen = {audit.digest(path) for draw in ("out", "out-mid") for path in inputs(OLD / draw / slug)}
    seen.update(audit.digest(Path(c.path)) for c in p.public)
    cases = audit.load_cases(folder, seen, hashes)
    for side in config.SIDES:
        for kind, count in ((VALIDATION, 4), (ADV_VALIDATION, 2)):
            path = folder / f"verify-{side}" / f"{kind}.json"
            data = json.loads(path.read_text())
            if len(data["cases"]) != count or data["info"]["quality"]["status"] != "pass":
                raise ValueError(f"{slug}: incomplete or unqualified draw")
            hashes[f"{side}-{kind}"] = audit.digest(Path(data["info"]["path"]))
    if len(cases) != 12 or any(c.time_limit != 60 for c in cases.values()):
        raise ValueError(f"{slug}: expected 12 inputs at 60s")
    return hashes, list(cases.values())


def freeze():
    if FROZEN.exists() or list(PANEL.glob("*/results/*.json")):
        raise ValueError("Existing confirmation, cannot refreeze")
    found = find_sources()
    manifest = {"target": audit.TARGET, "pairs": audit.PAIRS, "tie": str(audit.LOCAL_TIE),
                "portal_gap": str(audit.PORTAL_GAP), "metric": "matched_mean", "labels": audit.digest(audit.LOCK),
                "problems": {}}
    for slug, row in PROBLEMS.items():
        hashes, _ = evidence(slug)
        paths = {sha: str(found[slug, sha]) for sha in row["sources"]}
        manifest["problems"][slug] = {"materials": hashes, "paths": paths}
    write(FROZEN, manifest)
    print("Frozen", audit.digest(FROZEN))


def check(slug):
    frozen = json.loads(FROZEN.read_text())
    evidence_now, cases = evidence(slug)
    record = frozen["problems"][slug]
    if (evidence_now != record["materials"] or frozen["labels"] != audit.digest(audit.LOCK)
            or frozen["target"] != audit.TARGET or frozen["pairs"] != audit.PAIRS
            or frozen["tie"] != str(audit.LOCAL_TIE) or frozen["portal_gap"] != str(audit.PORTAL_GAP)
            or frozen["metric"] != "matched_mean"):
        raise ValueError(f"{slug}: frozen protocol or inputs changed")
    return record, cases


def measure(slug):
    record, cases = check(slug)
    p = problem.load(ROOT / "data/problems" / slug)
    folder = PANEL / slug
    for sha, path in record["paths"].items():
        result = folder / "results" / (sha[:12] + ".json")
        if result.exists():
            continue
        source = Path(path).read_bytes()
        if hashlib.sha256(source).hexdigest() != sha:
            raise ValueError("solver bytes changed")
        start = time.monotonic()
        report = engine.evaluate(source.decode(), cases, slug=slug, python=PYTHON, checker=p.checker,
                                 workers=4, keep=folder / "keep" / sha[:12])
        write(result, report.to_dict() | {"solver_sha256": sha, "frozen_sha256": audit.digest(FROZEN)})
        print(slug, sha[:12], dict(Counter(r.status for r in report.results)), round(time.monotonic()-start), flush=True)


def compare():
    reference = json.loads(REFERENCE.read_text()) if REFERENCE.exists() else None
    if reference and audit.digest(FROZEN) != reference["frozen_sha256"]:
        raise ValueError("The archived confirmation manifest changed")
    label_path = OLD / "portal.json"
    if audit.digest(label_path) != json.loads(audit.LOCK.read_text())["portal_sha256"]:
        raise ValueError("portal labels changed")
    labels = json.loads(label_path.read_text(), parse_float=Decimal)
    policy = paired.promotion_policy(config.load(), matched_pilot=True)
    rows = {}
    for slug, rec in PROBLEMS.items():
        check(slug)
        for sha in rec["sources"]:
            result = json.loads((PANEL/slug/"results"/(sha[:12]+".json")).read_text())
            if result["solver_sha256"] != sha or result["frozen_sha256"] != audit.digest(FROZEN):
                raise ValueError(f"{slug}: wrong solver or evidence")
        row, fingerprint = audit.panel(PANEL/slug, rec["sources"], set(), policy)
        if reference and fingerprint != reference["problems"][slug]["digest"]:
            raise ValueError(f"{slug}: recorded evidence changed since confirmation")
        scores = {sha: labels[slug][sha[:12]] for sha in rec["sources"]}
        profiles = row.pop("profiles")
        stats, _ = audit.compare(profiles, scores)
        rows[slug] = row | stats | {"digest": fingerprint, "means": {s:p["matched_mean"] for s,p in profiles.items()}}
        print(slug, stats)
    totals = {k: sum(r[k] for r in rows.values()) for k in
              ("right", "tied", "wrong", "no_lead", "distinguishing", "cases", "rows", "unmeasured")}
    verdict = audit.verdict(totals)
    write(NEW/"comparison.json", {"problems": rows, "totals": totals, "confirmation": verdict})
    print(totals, verdict)
    return {"pass":0, "fail":1, "incomplete":2}[verdict]


def export_generators(out: Path):
    """Export only verified scripts and their draw parameters. Never reuse seeds, inputs or solver results."""
    from benchmarks.quality_draw import knobs
    if compare():
        raise ValueError("confirmation did not pass")
    out.mkdir(parents=True)
    for slug in PROBLEMS:
        record, _ = check(slug)
        for side in config.SIDES:
            for kind in (VALIDATION, ADV_VALIDATION):
                info = json.loads((PANEL / slug / f"verify-{side}" / f"{kind}.json").read_text())["info"]
                code = Path(info["path"]).read_bytes()
                if (hashlib.sha256(code).hexdigest() != record["materials"][f"{side}-{kind}"]
                        or info["knobs"] != knobs(slug, kind)):
                    raise ValueError(f"{slug}: generator or parameters changed")
                dest = out / slug / f"{side}-author" / kind
                write(dest / "knobs.json", info["knobs"])
                (dest / "generator.py").write_bytes(code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "run", "compare", "export"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.environ["FORA_REGISTRY"] = str(OLD / "registry")
    if args.action == "freeze":
        freeze()
    elif args.action == "export":
        if not args.out:
            parser.error("export requires --out")
        export_generators(args.out)
    elif args.action == "run":
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(measure, PROBLEMS))
    else:
        raise SystemExit(compare())
