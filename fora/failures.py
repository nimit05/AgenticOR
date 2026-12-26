"""Failure details (issues 04, 19 and 20 of the issue register: capture the failure before changing anything).
Standard library only. Generic: nothing here names a problem.

Whenever a required case fails (pin qualification, a rollback or qualification recheck, C1/C2, the repair loop, a
comparison gate), the evidence is the engine's RunResult (fora.engine records it for every run): the solver's
outcome and the published checker's outcome are kept APART, because they call for different fixes.

    solver    "exited" (code 0), "crash" (a non-zero exit code or a signal), "timeout" (killed at the limit),
              "memory" (over 4 GB), "host_slept" (not measured); the exit code, the signal, the elapsed and limit
              seconds, the peak memory, the host-sleep seconds and the solver-reported time to its first validated
              complete answer (CONTRACTS.md, progress line)
    output    the exact solution file: its kept path (in the run folder), SHA-256 and byte size against the
              16 MiB limit (fora.engine.MAX_SOLUTION_BYTES); "written" false when the solver wrote nothing
    checker   "feasible", "infeasible", "error" (the checker failed: never the solver's fault) or "not_run" (no
              usable answer to judge: no file, over the size limit, not JSON); the checker's message, its first
              line, the objectives and the checker version

detail() builds the record from a RunResult (or a row dict with the same field names, e.g. A5's review rows);
compact()/compact_block() render it for the A1 and A2 repair prompts (a few lines, no raw instance data).

Diagnostic (read-only on the registry; writes only to --out):

    starter/.venv/bin/python -m fora.failures replay SLUG [--hash H ...] --out DIR [--no-public] [--workers 2]

replays the exact recorded bytes of the key's suspended hashes (or --hash prefixes) natively on the public cases and
the registry's required regression cases with the published checker, and writes per hash the report, the kept
outputs and logs, and details.json; DIR/summary.json lists every failing input with its termination status, the
checker's first line, the output bytes and the elapsed time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from fora.types import (CHECKER_ERROR, CRASH, HOST_SLEPT, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK, TIMEOUT,
                        TOO_LARGE)

LIMIT_BYTES = 16 * 1024 * 1024  # = fora.engine.MAX_SOLUTION_BYTES (kept here so the module stays import-light)
FIRST_LINE = 200  # characters of the checker's message shown in a compact line
PROMPT_ROWS = 8  # failing rows shown to an author
PROMPT_CHARS = 2500
NOT_JUDGED = {NO_OUTPUT: "no solution file", TOO_LARGE: "the solution file is over the size limit",
              INVALID_JSON: "the solution file is not a valid answer", TIMEOUT: "killed at the time limit",
              CRASH: "the solver crashed", MEMORY: "the solver exceeded the memory limit",
              HOST_SLEPT: "the host slept through the run (not measured)"}


def _get(row, name: str, default=None):
    if isinstance(row, dict):
        return row.get(name, default)
    return getattr(row, name, default)


def _code_from(message: str) -> tuple[int | None, int | None]:
    """(exit code, signal) named in an engine message ("Exited with code N", "Killed by signal N")."""
    code = re.search(r"Exited with code (-?\d+)", message or "")
    sig = re.search(r"Killed by signal (\d+)", message or "")
    return (int(code.group(1)) if code else None), (int(sig.group(1)) if sig else None)


def first_line(message: str | None, limit: int = FIRST_LINE) -> str:
    """The checker's first line (an engine message is one line; a checker's violations are joined by "; ")."""
    text = str(message or "").strip()
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    head = line.split("; ")[0] if line.startswith("Infeasible: ") else line
    return head[:limit]


def _file_facts(path) -> tuple[int | None, str | None]:
    if not path:
        return None, None
    try:
        data = Path(str(path)).read_bytes()
    except OSError:
        return None, None
    return len(data), hashlib.sha256(data).hexdigest()


def solver_outcome(row) -> str:
    status = _get(row, "status")
    if status == HOST_SLEPT:
        return "host_slept"
    if status == TIMEOUT:
        return "timeout"
    if status == MEMORY:
        return "memory"
    if status == CRASH:
        return "crash"
    return "exited"


def checker_outcome(row) -> str:
    status = _get(row, "status")
    if status == OK:
        return "feasible" if _get(row, "checked", True) else "not_run"
    if status == INFEASIBLE:
        return "infeasible"
    if status == CHECKER_ERROR:
        return "error"
    return "not_run"


def detail(row, case=None, *, checker_version: str | None = None, canonical: str | None = None) -> dict:
    """The failure record of one run (a fora.types.RunResult, or a dict with the same field names). `case`: its
    fora.types.Case (input path, kind, expected); `checker_version`: the published checker's digest."""
    status = _get(row, "status")
    message = str(_get(row, "message") or "")
    code, sig = _get(row, "exit_code"), _get(row, "signal")
    if code is None and sig is None:
        code, sig = _code_from(message)
        if code is None and sig is None and solver_outcome(row) == "exited" and status != HOST_SLEPT:
            code = 0  # the engine only judges an answer after a clean exit
    solution = _get(row, "solution")
    size, digest = _get(row, "output_bytes"), _get(row, "output_sha256")
    if size is None and solution:
        size, digest = _file_facts(solution)
    written = True if size is not None else False if status in (NO_OUTPUT, TIMEOUT, CRASH, MEMORY) else None
    path = _get(case, "path") if case is not None else None
    inp = {"path": path, "bytes": None, "canonical": canonical}
    if path and Path(str(path)).is_file():
        inp["bytes"] = Path(str(path)).stat().st_size
    expected = (_get(case, "expected") or {}) if case is not None else {}
    outcome = checker_outcome(row)
    return {
        "case": _get(row, "case"), "kind": _get(case, "kind") if case is not None else _get(row, "kind"),
        "status": status, "measured": status not in (HOST_SLEPT, CHECKER_ERROR),  # = RunResult.measured
        "input": inp,
        "solver": {"outcome": solver_outcome(row), "exit_code": code, "signal": sig,
                   "timed_out": status == TIMEOUT, "elapsed_s": _get(row, "seconds"), "limit_s": _get(row, "limit"),
                   "peak_mb": _get(row, "peak_mb"), "host_slept_s": _get(row, "slept", 0.0),
                   "attempts": _get(row, "attempts", 1), "first_feasible_s": _get(row, "first_feasible_s")},
        "output": {"written": written,
                   "path": solution, "bytes": size, "sha256": digest, "limit_bytes": LIMIT_BYTES,
                   "over_limit": bool(size is not None and size > LIMIT_BYTES) or status == TOO_LARGE},
        "checker": {"outcome": outcome, "message": message[:600], "first_line": first_line(message),
                    "why_not_run": NOT_JUDGED.get(status) if outcome == "not_run" else None,
                    "objective": _get(row, "objective"), "claimed": _get(row, "claimed"),
                    "version": checker_version or (expected or {}).get("checker"),
                    "known_feasible": (expected or {}).get("feasible") is True,
                    "witness_objective": (expected or {}).get("witness_objective")},
        "log_tail": "\n".join(str(_get(row, "log") or "").strip().splitlines()[-6:])[-800:],
    }


def failed(row) -> bool:
    return _get(row, "status") not in (OK, HOST_SLEPT)


def _bytes(n) -> str:
    if n is None:
        return "none"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MiB"
    if n >= 1 << 10:
        return f"{n / 1024:.1f} KiB"
    return f"{n} B"


def compact(d: dict, *, requirements: list[str] | None = None, show_target: bool = True) -> str:
    """One line for an author: status, the solver's termination, sizes, and the checker's first line."""
    s, o, c = d["solver"], d["output"], d["checker"]
    term = s["outcome"]
    if s.get("signal") is not None:
        term += f" (signal {s['signal']})"
    elif s.get("exit_code") not in (None, 0) or s["outcome"] == "crash":
        term += f" (exit code {s.get('exit_code')})"
    elif s["outcome"] == "exited":
        term += " (exit code 0)"
    elapsed = s.get("elapsed_s")
    parts = [f"{d['case']} [{d.get('kind')}]: {d['status']}",
             f"solver {term} after {elapsed:.1f}/{s.get('limit_s')} s" if isinstance(elapsed, (int, float))
             else f"solver {term}"]
    if s.get("peak_mb") is not None:
        parts.append(f"peak {s['peak_mb']:.0f} MB")
    if s.get("first_feasible_s") is not None:
        parts.append(f"first validated answer at {s['first_feasible_s']:.1f} s")
    if d["input"].get("bytes") is not None:
        parts.append(f"input {_bytes(d['input']['bytes'])}")
    out = f"output {_bytes(o.get('bytes'))}" + (f" OVER the {_bytes(o['limit_bytes'])} limit" if o.get("over_limit") else "")
    if o.get("sha256"):
        out += f" sha256 {o['sha256'][:12]}"
    parts.append(out)
    judged = f"checker {c['outcome']}" + (f" ({c['why_not_run']})" if c.get("why_not_run") else "")
    if c["outcome"] in ("infeasible", "error") and c.get("first_line"):
        judged += f": {c['first_line']}"
    parts.append(judged)
    if c.get("known_feasible"):
        target = c.get("witness_objective") if show_target else None
        parts.append("a feasible solution is known" + (f" (objective {target:.10g})"
                                                       if isinstance(target, (int, float)) else ""))
    if requirements:
        parts.append("requirements " + ", ".join(sorted(set(requirements))[:8]))
    return "; ".join(parts)


def compact_block(details: list[dict], *, requirements: dict[str, list[str]] | None = None,
                  rows: int = PROMPT_ROWS, chars: int = PROMPT_CHARS) -> str:
    """The prompt section body: one compact line per failing case (solver and checker outcomes apart)."""
    lines = [f"- {compact(d, requirements=(requirements or {}).get(d['case']), show_target=False)}"
             for d in details[:rows]]
    if len(details) > rows:
        lines.append(f"- ... and {len(details) - rows} more failing case(s)")
    text = "\n".join(lines)
    return text if len(text) <= chars else text[:chars - 4].rstrip() + " ..."


def requirement_ids(findings, cases: list[str]) -> dict[str, list[str]]:
    """Requirement ids a review's findings tie to each failing case (a finding naming the case and a requirement)."""
    out: dict[str, list[str]] = {}
    for f in findings or []:
        req = _get(f, "requirement")
        text = str(_get(f, "observation") or "")
        if not req:
            continue
        for name in cases:
            if name and name in text:
                out.setdefault(name, []).append(str(req))
    return out


def capture(report, cases, *, names=None, checker_version: str | None = None) -> dict[str, dict]:
    """{case name: detail} for the failing rows of a fora.types.Report (or only `names`)."""
    meta = {c.name: c for c in cases or []}
    wanted = set(names) if names is not None else None
    out = {}
    for r in getattr(report, "results", None) or []:
        if (wanted is not None and r.case not in wanted) or (wanted is None and not failed(r)):
            continue
        out[r.case] = detail(r, meta.get(r.case), checker_version=checker_version)
    return out


def registry_note(d: dict) -> dict:
    """The part of a detail kept with a registry failure record (`failed_by[].detail`): small, no log."""
    return {"status": d["status"], "solver": {k: d["solver"].get(k) for k in ("outcome", "exit_code", "signal",
                                                                              "elapsed_s", "limit_s", "peak_mb",
                                                                              "first_feasible_s")},
            "output": {k: d["output"].get(k) for k in ("path", "bytes", "sha256", "over_limit")},
            "checker": {k: d["checker"].get(k) for k in ("outcome", "first_line", "version")}}


def witnesses(check: dict, cases) -> list[dict]:
    """The exact failed cases of a recheck or replay (fora.release.recheck / replay: "failed", "details") as
    witness dicts for fora.registry.suspend / add_regressions: each case with its captured failure ("failure",
    kept on the registry's failed_by entry as "detail"), so a suspension always names what failed (issue 21)."""
    index = {c.name: c for c in cases or []}
    found = (check or {}).get("details") or {}
    out = []
    for name in (check or {}).get("failed") or []:
        case = index.get(name)
        if case is None:
            continue
        item = case.to_dict()
        if found.get(name):
            item["failure"] = registry_note(found[name])
        out.append(item)
    return out


# ------------------------------------------------------------------------------- the diagnostic replay (read-only)


def replay(settings, problem, shas: list[str], out: Path, *, python: str, public: bool = True, workers: int = 2,
           log=print) -> dict:
    """Run the exact recorded bytes of `shas` natively on the problem's public cases (with `public`) and the key's
    regression suite with the published checker; write everything under `out` (never to the registry)."""
    from fora import engine, recompute, registry, selection

    out = Path(out).resolve()
    if registry.location(settings).resolve() in (out, *out.parents):
        raise ValueError(f"{out} is inside the registry: the diagnostic replay never writes there")
    key = registry.key_of(problem, settings)
    suite = registry.regression_suite(settings, key)
    rows = {r.get("name"): r for r in registry.regression_rows(settings, key)}
    cases = [*(problem.public if public else ()), *suite["cases"]]
    required = selection.required_feasible(cases, strict=True) | {c.name for c in suite["cases"]}
    out.mkdir(parents=True, exist_ok=True)
    summary = {"problem": problem.slug, "key": key, "key_id": registry.key_id(key), "time": round(time.time(), 3),
               "registry": str(registry.location(settings)), "python": python, "workers": workers,
               "cases": [{"name": c.name, "kind": c.kind, "limit": c.time_limit, "path": c.path,
                          "bytes": Path(c.path).stat().st_size if Path(c.path).is_file() else None,
                          "canonical": (rows.get(c.name) or {}).get("canonical")} for c in cases],
               "missing": suite["missing"], "hashes": {}}
    for sha in shas:
        text = registry.solver_bytes(settings, key, sha).decode()
        folder = out / sha[:12]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "solve.sha256").write_text(sha + "\n")
        started = time.time()
        report = engine.evaluate(text, cases, slug=problem.slug, python=python,
                                 checker=recompute.latest(settings, problem, python), workers=workers,
                                 keep=folder / "outputs")
        failing = sorted(set(selection.feasibility_failures([report], cases, known_feasible=required,
                                                            direction=problem.direction))
                         | {r.case for r in report.results if r.measured and not r.ok and r.case in required})
        meta = {c.name: c for c in cases}
        details = {r.case: detail(r, meta.get(r.case), checker_version=key["checker"],
                                  canonical=(rows.get(r.case) or {}).get("canonical")) | {"failed": r.case in failing}
                   for r in report.results}
        (folder / "report.json").write_text(json.dumps(report.to_dict(), indent=2, default=str))
        (folder / "details.json").write_text(json.dumps(details, indent=2, default=str))
        summary["hashes"][sha] = {
            "seconds": round(time.time() - started, 1), "failed": failing,
            "unmeasured": sorted(r.case for r in report.results if not r.measured),
            "rows": [{"case": d["case"], "kind": d["kind"], "status": d["status"], "failed": d["failed"],
                      "solver": d["solver"]["outcome"], "exit_code": d["solver"]["exit_code"],
                      "signal": d["solver"]["signal"], "elapsed_s": d["solver"]["elapsed_s"],
                      "limit_s": d["solver"]["limit_s"], "peak_mb": d["solver"]["peak_mb"],
                      "output_bytes": d["output"]["bytes"], "output_sha256": d["output"]["sha256"],
                      "checker": d["checker"]["outcome"], "checker_first_line": d["checker"]["first_line"]}
                     for d in details.values()]}
        (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        log(f"{problem.slug} {sha[:12]}: {len(cases)} case(s), failed {failing}")
        for d in details.values():
            log(f"  {'FAIL' if d['failed'] else 'ok  '} {compact(d)}")
    return summary


def default_hashes(settings, key: dict) -> list[str]:
    """The key's suspended hashes, then the incumbent and the designated fallback (each once)."""
    from fora import registry

    view = registry.view(settings, key)
    found = list(view["suspended"]) + [s for s in (view["incumbent"], view["fallback"]) if s]
    return list(dict.fromkeys(s for s in found if registry.record(settings, key, s) is not None))


def main(argv=None) -> None:
    from fora import config, registry

    parser = argparse.ArgumentParser(prog="python -m fora.failures", description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    sub = parser.add_subparsers(dest="command", required=True)
    p_rep = sub.add_parser("replay", help="replay recorded bytes natively and capture failure details (read-only)")
    p_rep.add_argument("slug")
    p_rep.add_argument("--hash", dest="hashes", action="append", default=[], help="a recorded hash or prefix (repeat)")
    p_rep.add_argument("--out", required=True, help="where the details go (never the registry)")
    p_rep.add_argument("--no-public", action="store_true", help="the regression cases only")
    p_rep.add_argument("--workers", type=int, default=2, help="cases at once (default 2, the sandbox's vCPUs)")
    args = parser.parse_args(argv)
    settings = config.load()
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    problem = registry._problem(data_dir, args.slug)
    if problem is None:
        raise SystemExit(f"{args.slug}: no problem data under {data_dir} (pass --data)")
    key = registry.key_of(problem, settings)
    if not registry.home(settings, key).is_dir():
        raise SystemExit(f"{args.slug}: no registry key {registry.key_id(key)} under {registry.location(settings)}")
    out = Path(args.out).resolve()
    if registry.location(settings).resolve() in (out, *out.parents):
        raise SystemExit("--out must be outside the registry: the diagnostic replay never writes there")
    shas = [registry._resolve(settings, key, h) for h in args.hashes] or default_hashes(settings, key)
    if not shas:
        raise SystemExit(f"{args.slug}: no suspended, incumbent or fallback hash recorded; pass --hash")
    from fora.coordinator import algorithm_python

    python = algorithm_python(settings.root)
    if not python:
        raise SystemExit("no algorithm interpreter under .envs/ (build it first, see README)")
    summary = replay(settings, problem, shas, out, python=python, public=not args.no_public,
                     workers=max(1, args.workers))
    print(json.dumps({sha[:12]: {"failed": h["failed"], "seconds": h["seconds"]} for sha, h in summary["hashes"].items()},
                     indent=2), file=sys.stdout)


if __name__ == "__main__":
    main()
