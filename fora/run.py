"""Run the workflow over problems. Owner: COORD agent.

    starter/.venv/bin/python -m fora.run [SLUG ...] [--phase baseline|improve|all] [--concurrency N]
        [--data DIR] [--no-docker] [--python ALGO_PY] [--run-id ID] [--set section.key=value ...]

Pass 1 runs the baseline phase for every problem (concurrently, one coordinator process each), pass 2
the improve phase. Prints a summary table: per problem the released candidate, its public objectives,
held-out results, Docker verdict, model calls and tokens (from the run records), minutes. The summary is
also saved as runs/summary-<time>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fora import config
from fora import problem as problem_loader
from fora.coordinator import STATE, algorithm_python, latest_run, parse_sets

_print_lock = threading.Lock()


def ensure_environment(root: Path, data_dir: Path, log=print) -> str:
    """The algorithm environment, built by the starter toolkit from the image lock (reused when ready)."""
    from frontieror.config import Project
    from frontieror.data import load_image
    from frontieror.environment import ensure_local

    image_root = data_dir.parent if (data_dir / "image" / "image.json").is_file() else root
    image = load_image(Project(image_root, [], {}))
    env = ensure_local(Project(root, [], {}), image, log)
    return str(env.python)


def _say(line: str) -> None:
    with _print_lock:
        print(line, flush=True)


def run_coordinator(slug: str, phase: str, *, root: Path, run_id: str, python: str, data: str | None,
                    sets: list[str], out: Path) -> int:
    """One coordinator process; its output is shown with a [slug] prefix and saved to `out`."""
    command = [sys.executable, "-m", "fora.coordinator", slug, "--phase", phase, "--run-id", run_id,
               "--python", python]
    if data:
        command += ["--data", data]
    for item in sets:
        command += ["--set", item]
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    prefix = f"[{slug}]"
    with out.open("a") as saved:
        with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", bufsize=1) as process:
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip("\n")
                shown = line if line.startswith(prefix) else f"{prefix} {line}"
                _say(shown)
                saved.write(shown + "\n")
                saved.flush()
            code = process.wait()
    _say(f"{prefix} {phase} phase exited with code {code}")
    return code


def run_pass(phase: str, slugs: list[str], *, root: Path, runs_dir: Path, run_ids: dict[str, str], python: str,
             data: str | None, sets: list[str], concurrency: int) -> dict[str, int]:
    def one(slug: str) -> int:
        try:
            return run_coordinator(slug, phase, root=root, run_id=run_ids[slug], python=python, data=data, sets=sets,
                                   out=runs_dir / slug / run_ids[slug] / f"{phase}.out")
        except Exception as error:  # a launcher failure for one problem never stops the others
            _say(f"[{slug}] could not run the {phase} phase: {type(error).__name__}: {error}")
            return -1

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        return dict(zip(slugs, pool.map(one, slugs), strict=True))


# ------------------------------------------------------------------------------------------- summary


def usage(run_dir: Path) -> dict[str, dict]:
    """Model calls and tokens per role from every calls*.jsonl record of a run (the coordinator's and the
    OpenEvolve workers'); duplicate rows are counted once."""
    roles: dict[str, dict] = {}
    seen: set = set()
    for path in sorted(run_dir.rglob("calls*.jsonl")):
        with path.open(errors="replace") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                key = (row.get("time"), row.get("role"), row.get("model"), "error" in row)
                if key in seen:
                    continue
                seen.add(key)
                role = str(row.get("role") or "?").split(":")[0]
                entry = roles.setdefault(role, {"calls": 0, "errors": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                "total_tokens": 0})
                if "error" in row:
                    entry["errors"] += 1
                    continue
                entry["calls"] += 1
                for name, value in (row.get("usage") or {}).items():
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        entry[name] = entry.get(name, 0) + value
    for entry in roles.values():
        if not entry["total_tokens"]:
            entry["total_tokens"] = entry.get("prompt_tokens", 0) + entry.get("completion_tokens", 0) \
                or entry.get("input_tokens", 0) + entry.get("output_tokens", 0)
    return roles


def summarize_problem(runs_dir: Path, slug: str, run_id: str | None, exits: dict | None = None) -> dict:
    run_id = run_id or latest_run(runs_dir, slug)
    row: dict = {"slug": slug, "run_id": run_id, "status": "missing", "released": None, "public": {},
                 "held_out": {}, "docker": None, "calls": {}, "tokens": 0, "minutes": None, "unresolved": [],
                 "exit": exits or {}}
    if not run_id:
        row["unresolved"] = ["no run found"]
        return row
    run_dir = runs_dir / slug / run_id
    state_path = run_dir / STATE
    if not state_path.is_file():
        row["unresolved"] = [f"no {STATE} in {run_dir}"]
        return row
    state = json.loads(state_path.read_text())
    release = state.get("release")
    incumbent = state.get("incumbent") or {}
    row["status"] = state.get("status")
    if release:
        row["released"] = {"candidate": release.get("candidate"), "origin": release.get("origin"),
                           "method": release.get("method"), "phase": release.get("phase"),
                           "sha256": release.get("sha256")}
        row["public"] = release.get("public", {})
        row["held_out"] = {"stress": release.get("stress"), "regression": release.get("regression")}
        row["docker"] = (release.get("docker") or {}).get("status")
    elif state.get("releases"):
        row["docker"] = (state["releases"][-1].get("docker") or {}).get("status")
    comparison_path = run_dir / "comparison.json"
    if comparison_path.is_file():
        comparison = json.loads(comparison_path.read_text())
        released_id = (release or {}).get("candidate") or incumbent.get("id")
        for r in comparison.get("rows", []):
            if r.get("candidate") == released_id and r.get("validation"):
                row["held_out"]["validation"] = r["validation"]
                break
        row["selection"] = {"winner": comparison.get("winner"), "why": comparison.get("why"),
                            "skipped": {r["variant"]: r["skipped"] for r in comparison.get("rows", []) if r.get("skipped")}}
    row["incumbent"] = {k: incumbent.get(k) for k in ("id", "origin", "method", "released")} if incumbent else None
    row["calls"] = usage(run_dir)
    row["tokens"] = sum(r.get("total_tokens", 0) for r in row["calls"].values())
    spent = (state.get("clock") or {}).get("spent_s")
    row["minutes"] = round(spent / 60, 1) if isinstance(spent, (int, float)) else None
    row["unresolved"] = list(state.get("unresolved") or [])
    return row


def summarize(runs_dir: Path, slugs: list[str], run_ids: dict[str, str | None] | str | None = None,
              exits: dict[str, dict] | None = None) -> dict:
    if not isinstance(run_ids, dict):
        run_ids = {slug: run_ids for slug in slugs}
    problems = [summarize_problem(runs_dir, slug, run_ids.get(slug), (exits or {}).get(slug)) for slug in slugs]
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "problems": problems,
            "released": sum(1 for p in problems if p["released"]), "total": len(problems)}


def table(summary: dict) -> str:
    head = ("problem", "status", "released", "public", "held-out", "docker", "calls", "tokens", "min", "unresolved")
    lines = [head]
    for p in summary["problems"]:
        rel = p["released"]
        public = ", ".join(f"{k}={v:.6g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in p["public"].items())
        held = []
        for kind in ("stress", "regression"):
            c = (p.get("held_out") or {}).get(kind)
            if c and c.get("total"):
                held.append(f"{kind} {c['ok']}/{c['total']}")
        val = (p.get("held_out") or {}).get("validation")
        if val and val.get("total"):
            held.append(f"validation {val['ok']}/{val['total']}")
        calls = sum(r.get("calls", 0) for r in p["calls"].values())
        lines.append((p["slug"], str(p["status"]), f"{rel['candidate']} ({rel['origin']})" if rel else "-",
                      public or "-", ", ".join(held) or "-", str(p["docker"] or "-"), str(calls), str(p["tokens"]),
                      "-" if p["minutes"] is None else f"{p['minutes']:.1f}", "; ".join(p["unresolved"])[:80] or "-"))
    widths = [max(len(row[i]) for row in lines) for i in range(len(head))]
    out = [" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) for row in lines]
    out.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(out) + f"\n{summary['released']}/{summary['total']} problems released"


# ----------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m fora.run", description="Run the five-agent workflow over problems.")
    parser.add_argument("slugs", nargs="*", help="problems to run (default: every problem in the data folder)")
    parser.add_argument("--phase", choices=("baseline", "improve", "all"), default="all")
    parser.add_argument("--concurrency", type=int, help="problems at once (default: fora.toml [run] concurrency)")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    parser.add_argument("--no-docker", action="store_true", help="skip the Docker replay at C5")
    parser.add_argument("--python", help="the algorithm environment's interpreter (default: build or reuse .envs/)")
    parser.add_argument("--run-id", help="run id (default: a new one; for --phase improve, each problem's latest)")
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args(argv)

    sets = list(args.set) + (["run.docker=false"] if args.no_docker else [])
    settings = config.load(overrides=parse_sets(sets))
    root = settings.root
    data_dir = Path(args.data).resolve() if args.data else settings.data_dir
    known = [p.slug for p in problem_loader.load_all(data_dir)]
    slugs = args.slugs or known
    unknown = sorted(set(slugs) - set(known))
    if unknown:
        raise SystemExit(f"Unknown problems {unknown}; available: {known}")

    python = args.python or (ensure_environment(root, data_dir) if (data_dir / "image").is_dir()
                             or (root / "data" / "image").is_dir() else algorithm_python(root))
    if not python:
        raise SystemExit("No algorithm environment: download the image (frontieror init) or pass --python")
    phases = ["baseline", "improve"] if args.phase == "all" else [args.phase]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.run_id:
        run_ids = {slug: args.run_id for slug in slugs}
    elif phases == ["improve"]:
        run_ids = {slug: latest_run(settings.runs_dir, slug) for slug in slugs}
        missing = [s for s, r in run_ids.items() if r is None]
        if missing:
            _say(f"No baseline run for {missing}; they are skipped")
            slugs = [s for s in slugs if run_ids[s]]
    else:
        run_ids = {slug: stamp for slug in slugs}
    concurrency = args.concurrency or int(settings.run.get("concurrency", 4))
    _say(f"Run {stamp}: {len(slugs)} problems, phases {phases}, concurrency {concurrency}, python {python}")
    exits: dict[str, dict] = {slug: {} for slug in slugs}
    for phase in phases:
        _say(f"=== pass: {phase} ===")
        codes = run_pass(phase, slugs, root=root, runs_dir=settings.runs_dir, run_ids=run_ids, python=python,
                         data=args.data, sets=sets, concurrency=concurrency)
        for slug, code in codes.items():
            exits[slug][phase] = code
    summary = summarize(settings.runs_dir, slugs, run_ids, exits)
    summary["run_ids"] = run_ids
    summary["phases"] = phases
    path = settings.runs_dir / f"summary-{stamp}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=str))
    _say(table(summary))
    _say(f"Summary saved to {path}")


if __name__ == "__main__":
    main()
