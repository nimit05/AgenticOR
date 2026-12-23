"""Plan task 12's first experiment, unsplittable multicommodity flow: a comparison harness (test-side tooling, not
framework logic). It runs the hand-written reference Lagrangian arc-pricing solver (tests/fixtures/relaxation/
umcf_lagrangian.py, a test asset) and, when given, an existing path-search solver (read-only: its bytes are read once and
run from the engine's own temporary folder) on the same instances under the framework's normal native runner
(fora.engine.evaluate: the same time limit, the same checker, the algorithm runtime), and reports for each instance the
checker's verdict, objective and time of each solver, the exact optimum where fora.relaxation can enumerate it, and the
reference solver's valid Lagrangian lower bound with its price-loop trace (run in-process).

    starter/.venv/bin/python -B -m tests.relaxation_compare --out DIR [--existing SOLVE.PY] [--public PROBLEM_DIR]
        [--limit SECONDS] [--repeats N]

Instances: the toy fixture's (tests/fixtures/problems/toyumcf, its own checker), plus the public instances of
--public PROBLEM_DIR (read-only, with that problem's checker). Writes DIR/comparison.json and nothing else.
Fixture rows are labelled "fixture", public rows "local measurement" (never a competition result).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

from fora import engine, problem as problems, relaxation
from fora.types import Case

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "fixtures" / "problems" / "toyumcf"
REFERENCE = ROOT / "fixtures" / "relaxation" / "umcf_lagrangian.py"
MODEL = ROOT / "fixtures" / "relaxation" / "umcf_model.py"
ENUMERATION_LIMIT = 1 << 16  # domain points over all blocks for the exact optimum (the fixture needs a few thousand)


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _optimum(model, instance: dict) -> dict:
    """The exact optimum by enumeration of the declared node-arc model, or why it could not be computed."""
    started = time.time()
    try:
        declared = model.relaxation_model(instance)
        norm = relaxation.normalize(declared["model"], declared["relaxed"], requirements=declared["requirements"])
        points = sum(2 ** len(block) for block in norm.blocks)
        if points > ENUMERATION_LIMIT:
            return {"value": None, "why": f"{points} block points: beyond this harness's enumeration limit "
                                          f"({ENUMERATION_LIMIT}); the best known objective is reported instead",
                    "seconds": round(time.time() - started, 3)}
        found = relaxation.optimum(norm)
        return {"value": found.value, "points": found.points, "seconds": round(time.time() - started, 3)}
    except relaxation.RelaxationError as error:
        return {"value": None, "why": f"{type(error).__name__}: {error}", "seconds": round(time.time() - started, 3)}


def _row(report) -> dict:
    r = report.results[0]
    return {"status": r.status, "objective": r.objective, "seconds": round(r.seconds, 3), "limit": r.limit,
            "message": (r.message or "")[:200]}


def compare(out: Path, *, python: str, existing: Path | None = None, public: Path | None = None, limit: int = 10,
            repeats: int = 1) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reference_code = REFERENCE.read_text()
    reference = engine.compose(reference_code)
    solvers = {"lagrangian": {"source": reference, "path": str(REFERENCE),
                              "sha256": hashlib.sha256(reference_code.encode()).hexdigest()}}
    if existing is not None:
        text = Path(existing).read_text()  # read once; never written anywhere but the engine's temporary folder
        solvers["existing"] = {"source": text if engine.has_loader(text) else engine.compose(text),
                               "path": str(existing), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    model = _module(MODEL, "umcf_model_compare")
    module = _module(REFERENCE, "umcf_reference_compare")
    groups = [("fixture", problems.load(FIXTURE))]
    if public is not None:
        groups.append(("local measurement", problems.load(Path(public))))
    rows = []
    for label, prob in groups:
        for case in prob.public:
            case = Case(case.name, case.path, int(limit), case.kind)
            instance = json.loads(Path(case.path).read_text())
            row = {"instance": case.name, "problem": prob.slug, "label": label, "limit": int(limit),
                   "optimum": _optimum(model, instance)}
            for name, solver in solvers.items():
                runs = [_row(engine.evaluate(solver["source"], [case], slug=prob.slug, python=python,
                                             checker=prob.checker, workers=1)) for _ in range(max(1, int(repeats)))]
                row[name] = {"runs": runs, "ok": all(r["status"] == "ok" for r in runs),
                             "objective": max((r["objective"] for r in runs if r["objective"] is not None), default=None),
                             "seconds": max(r["seconds"] for r in runs)}
            _solution, trace = module.run(instance, time.monotonic() + 0.9 * limit)
            row["lagrangian"]["trace"] = {k: trace.get(k) for k in ("bound", "valid", "guidance", "iterations", "stop",
                                                                   "kept", "recovery", "master", "overloaded")}
            opt = row["optimum"].get("value")
            bound = trace.get("bound")
            row["bound_valid"] = None if opt is None or bound is None else relaxation.at_most(bound, opt)
            known = [row[n]["objective"] for n in solvers if row[n]["ok"] and row[n]["objective"] is not None]
            best = opt if opt is not None else (min(known) if known else None)
            row["best_known"] = best
            for name in solvers:
                value = row[name]["objective"]
                row[name]["gap_to_best"] = None if best is None or value is None else round(value - best, 9)
            if bound is not None and known:
                row["lagrangian_gap"] = round(min(known) - bound, 9)  # feasible minus valid lower bound
            rows.append(row)
    result = {"experiment": "plan task 12, first experiment: unsplittable multicommodity flow, arc pricing",
              "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": python, "limit": int(limit), "repeats": int(repeats),
              "solvers": {n: {k: v for k, v in s.items() if k != "source"} for n, s in solvers.items()},
              "tolerance": relaxation.TOLERANCE, "rows": rows}
    (out / "comparison.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def main(argv=None) -> int:
    from tests.support import algo_python

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--existing")
    parser.add_argument("--public")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    result = compare(Path(args.out), python=algo_python(), existing=Path(args.existing) if args.existing else None,
                     public=Path(args.public) if args.public else None, limit=args.limit, repeats=args.repeats)
    for row in result["rows"]:
        parts = [f"{row['label']}: {row['problem']}/{row['instance']}", f"optimum {row['optimum'].get('value')}"]
        for name in result["solvers"]:
            parts.append(f"{name} {'ok' if row[name]['ok'] else 'FAIL'} {row[name]['objective']} in "
                         f"{row[name]['seconds']} s")
        parts.append(f"bound {row['lagrangian']['trace']['bound']} (valid: {row['bound_valid']})")
        print("; ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
