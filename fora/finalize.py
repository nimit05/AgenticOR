"""Compare completed A3 leaders with the exact protected controls and stage an offline package for review.

No portal, model calls, release approval or registry writes. Each session gets one final panel.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import random
import re
import tempfile
from dataclasses import replace
from pathlib import Path
from statistics import fmean

from fora import config, coordinator, engine, evolution, feasibility, history, panel_worker, problem, registry, suites
from fora.types import ADV_VALIDATION, VALIDATION, Candidate, Case, score

MARGIN = 0.0002


def decision(cases, direction, control, leader):
    """Matched ratios on fresh cases. Public gates are checked separately. Preserve inconclusive challengers."""
    gains, losses, advisory = [], [], []
    best = min if direction == "minimize" else max
    for case in cases:
        a, b = control[case.name], leader[case.name]
        if b is None:
            (advisory if feasibility.extreme(case) else losses).append(case.name)
        values = [v for v in (a, b, suites.witness_objective(case)) if v is not None]
        if not values:
            gains.append(0.0)
            continue
        ref = best(values)
        gains.append((score(b, ref, direction) if b is not None else 0.0)
                     - (score(a, ref, direction) if a is not None else 0.0))
    rng = random.Random(7)
    means = sorted(fmean(rng.choices(gains, k=len(gains))) for _ in range(4000))
    low, high, gain = means[200], means[3799], fmean(gains)
    if losses:
        verdict = "failed ordinary cases"
    elif low > 0 and gain > MARGIN:
        verdict = "improved"
    elif high < 0 and gain < -MARGIN:
        verdict = "worse"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "gain": gain, "range90": [low, high], "ordinary_failures": losses,
            "advisory_failures": advisory, "better": sum(x > 1e-6 for x in gains), "worse": sum(x < -1e-6 for x in gains)}


def measure(raw, spec, cases, python):
    return panel_worker.objectives(raw.decode(), cases, slug=spec.slug, python=python, checker=spec.checker,
                                   workers=evolution.LANE_WORKERS, limit=evolution.LANE_MEMORY_MB)


def validate(folder, spec, key, rows, base):
    state = history.read(folder / evolution.CHECKPOINT)
    if (state.get("status") != "complete" or state.get("problem") != spec.slug
            or state.get("key") != registry.key_id(key) or not state.get("development")):
        raise ValueError(f"{spec.slug}: needs a complete, compatible session with development hashes")
    raw = (folder / "leader.py").read_bytes()
    candidate = Candidate(evolution.body(raw), "A3")
    if (registry.sha256(raw) != state.get("leader_sha256") or engine.compose(candidate.solver).encode() != raw
            or candidate.id != state["leader"] or state["standings"].get(candidate.id) is None):
        raise ValueError(f"{spec.slug}: unconfirmed or altered leader")
    seen, names, cases = set(state["development"]), {c.name for c in spec.public}, []
    seen.update(evolution.case_hash(c) for c in spec.public)
    for row in rows:
        c = Case.from_dict(row)
        c = replace(c, path=str((base / c.path).resolve()))
        sha = evolution.case_hash(c)
        if c.name in names or sha in seen:
            raise ValueError(f"{spec.slug}: repeated or previously exposed final case {c.name}")
        if c.kind not in (VALIDATION, ADV_VALIDATION) or c.time_limit <= 0:
            raise ValueError(f"{spec.slug}: expected A5 validation cases with a positive time limit")
        cases.append(c)
        names.add(c.name)
        seen.add(sha)
    if sum(not feasibility.extreme(c) for c in cases) < 2:
        raise ValueError(f"{spec.slug}: need at least two ordinary final cases")
    return raw, cases


def compare(folder, spec, cases, control, leader, python):
    """Bind the panel before the first evaluation. A repeated invocation uses the saved decision."""
    plan = {"control": registry.sha256(control), "leader": registry.sha256(leader),
            "cases": [(c.to_dict() | {"path": evolution.case_hash(c)}) for c in (*spec.public, *cases)]}
    file = folder / "final-comparison.json"
    previous = history.read(file)
    if file.exists() and previous.get("plan") != plan:
        raise ValueError(f"{spec.slug}: final panel or controls changed")
    paired = [*spec.public, *cases]
    if previous.get("complete"):
        a, b = previous["control_objectives"], previous["leader_objectives"]
    else:
        history.atomic(file, json.dumps({"plan": plan, "complete": False}, indent=2))
        a = measure(control, spec, paired, python)
        b = measure(leader, spec, paired, python)
        if [evolution.case_hash(c) for c in paired] != [c["path"] for c in plan["cases"]]:
            raise ValueError(f"{spec.slug}: panel changed during evaluation")
    if any(a[c.name] is None for c in spec.public):
        raise ValueError(f"{spec.slug}: control failed a public case, inspect before packaging")
    result = decision(cases, spec.direction, a, b)
    if any(b[c.name] is None for c in spec.public):
        result["verdict"] = "failed public cases"
    result.update(complete=True, plan=plan, control_objectives=a, leader_objectives=b)
    if previous.get("complete") and previous != result:
        raise ValueError(f"{spec.slug}: stored decision disagrees with its evidence")
    history.atomic(file, json.dumps(result, indent=2))
    return result


def prepare(settings, specs, session, panels, out, python):
    """Preflight all entrants, then compare sequentially. Publish the package directory atomically."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}", session):
        raise ValueError("invalid session name")
    if out.exists():
        raise ValueError("choose an unused output directory")
    tests = history.read(panels)
    if not tests or tests.keys() - specs.keys():
        raise ValueError("expected final panels keyed by known problem slugs")
    programs, choices, work, tokens = {}, {}, {}, {}
    for slug, spec in specs.items():
        key = registry.key_of(spec, settings)
        view = registry.view(settings, key)
        sha = view["incumbent"]
        if not sha or sha not in view["eligible"] or sha in view["suspended"]:
            raise ValueError(f"{slug}: no eligible control")
        tokens[slug] = key, view["token"]
        programs[slug] = registry.solver_bytes(settings, key, sha)
        choices[slug] = {"selected": sha, "control": sha, "reason": "unchanged"}
        if slug in tests:
            folder = settings.root / "state/evolution" / slug / session
            leader, cases = validate(folder, spec, key, tests[slug], panels.resolve().parent)
            h = registry.sha256(leader)
            if h in view["suspended"]:
                raise ValueError(f"{slug}: suspended leader")
            choices[slug].update(leader=h, session=session)
            if h == sha:
                choices[slug]["reason"] = "leader matches control"
            else:
                work[slug] = folder, leader, cases

    for slug, (folder, leader, cases) in work.items():
        record = compare(folder, specs[slug], cases, programs[slug], leader, python)
        row = choices[slug]
        row.update(reason=record["verdict"], gain=record["gain"], range90=record["range90"],
                   evidence=registry.sha256((folder / "final-comparison.json").read_bytes()))
        if record["verdict"] == "improved":
            programs[slug] = leader
            row["selected"] = row["leader"]
        history.capture(settings, slug, folder)

    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "review"
        for slug, raw in programs.items():
            history.atomic(stage / "algorithms" / slug / "solve.py", raw)
            if slug in work:
                folder, leader, _ = work[slug]
                history.atomic(stage / "evidence" / slug / "leader.py", leader)
                history.atomic(stage / "evidence" / slug / "comparison.json", (folder / "final-comparison.json").read_bytes())
        history.atomic(stage / "manifest.txt", "".join(
            f"{registry.sha256(programs[s])}  {s}/solve.py\n" for s in sorted(programs)))
        history.atomic(stage / "decision.json", json.dumps({"status": "review required", "problems": choices}, indent=2))
        for slug, (key, token) in tokens.items():
            if registry.view(settings, key)["token"] != token:
                raise ValueError(f"{slug}: registry changed during comparison")
        stage.rename(out)
    return choices


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--panels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = config.load()
    specs = {p.slug: p for p in problem.load_all(settings.data_dir)}
    lock = settings.root / "state/evolution/.lock"
    with lock.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        choices = prepare(settings, specs, args.session, args.panels, args.out, coordinator.algorithm_python(settings.root))
    print(json.dumps(choices, indent=2))


if __name__ == "__main__":
    main()
