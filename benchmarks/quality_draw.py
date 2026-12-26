"""Build a solver-blind confirmation panel from the two archived A5 generators per problem."""
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fora import combined, config, coordinator, problem
from fora.agents import a5_checker as a5
from fora.panel_audit import LOCK
from fora.types import ADV_VALIDATION, VALIDATION, Budget, Context

ROOT = config.ROOT
OLD = ROOT / "state/scoring-20261226"
NEW = ROOT / "state/scoring-quality-20261227"
PANEL = NEW / "out"
PROBLEMS = json.loads(LOCK.read_text())["problems"]
PYTHON = coordinator.algorithm_python(ROOT)
DRAWS = range(21, 25)
# Repair the archived rotation generator by linking pairs of duties across its original partition.
# Each alternative covers the very same legs, retains total base hours, and has a different cost.
EXCHANGES = '''

def generate(seed, knobs):
    output = original_draw(seed, knobs)
    data = output["instance"]
    witness = output["witness"]
    cols, costs = data["constraint_matrix_A"]["columns"], data["cost_vector"]
    chosen = list(witness["selected_rotations"])
    rng = random.Random(seed + 107)
    rows = data["base_constraints"]["D_matrix"]["rows"] if data["has_base_constraints"] else []
    existing = set(tuple(c) for c in cols)
    for _ in range(3):
        rng.shuffle(chosen)
        for a,b in zip(chosen[::2], chosen[1::2]):
            if min(len(cols[a]),len(cols[b])) < 2:
                continue
            left, right = list(cols[a]), list(cols[b])
            i,j = rng.randrange(len(left)), rng.randrange(len(right))
            left[i],right[j] = right[j],left[i]
            pair = [tuple(sorted(left)),tuple(sorted(right))]
            if any(c in existing for c in pair):
                continue
            existing.update(pair)
            delta = rng.choice([-1,1]) if costs[a] > 1 else 1
            for c,k,change in zip(pair,[a,b],[delta,0]):
                witness["variable_values"][str(len(cols))] = 0.0
                cols.append(list(c))
                costs.append(costs[k]+change)
                for row in rows:
                    row.append(row[k])
    dims = data["dimensions"]
    nnz = sum(len(c) for c in cols)
    dims.update(num_cols=len(cols), num_nonzeroes=nnz, density_percent=100*nnz/(len(cols)*dims["num_rows"]))
    output["measures"] = {"num_cols":len(cols), "num_rows":dims["num_rows"], "choices_per_row":nnz/dims["num_rows"]}
    return output
'''


def knobs(slug, kind):
    hard = kind == ADV_VALIDATION
    sizes = [.4, .6] if hard else [.30, .45, .60, .70]
    result = []
    for i, level in enumerate(sizes):
        row = dict(size=level, density=.7 if hard else [.5, .5, .5, .4][i],
                   tightness=.85 if hard else [.5, .6, .6, .7][i], hardness=.8 if hard else [.4, .5, .5, .5][i],
                   features="none" if not hard and i == 1 else "all")
        if slug == "barnhart2000":
            row.update(density=[.78, .94, .84, .9][i], tightness=.85 if hard else .72)
        if slug == "nagy2015":
            row["dimensions"] = {"customers[]": ([155, 240] if hard else [90, 145, 199, 275])[i]}
        if slug == "wang2019_lmts":
            row.update(density=[.65, .82, .55, .75][i], tightness=[.7, .83][i] if hard else [.48, .72, .6, .8][i])
        result.append(row)
    return result


def prepare(slug, side, kind):
    name = combined.VERIFIERS[side]
    src = OLD / "out" / slug / name / "a5_private/suites"
    dst = PANEL / slug / name / "a5_private/suites"
    folder = a5.SUITES[kind]["folder"]
    code = (src / folder / "generator.py").read_text()
    if slug == "nagy2015" and side == "opus" and kind == ADV_VALIDATION:
        # Same-location delivery must precede pickup. Swapping these decreases intermediate load.
        point = "    pk = max(peak(R) for R in wit)"
        assert code.count(point) == 1
        code = code.replace(point, """    for R in wit:
        for i in range(1, len(R)):
            if R[i-1] == n + R[i]:
                R[i-1], R[i] = R[i], R[i-1]
""" + point)
    if slug == "hoffman1993" and side == "opus":
        assert code.count("def generate(") == 1
        code = code.replace("def generate(", "def original_draw(") + EXCHANGES
    (dst / folder).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / "seed.json", dst / "seed.json")
    (dst / folder / "generator.py").write_text(code)


def draw(job):
    slug, side, kind = job
    base = PANEL / slug / combined.VERIFIERS[side]
    target = base / (kind + ".json")
    if target.exists():
        return
    settings = config.load(overrides={"combined": {"enabled": True}, "run": {"literature": False}})
    ctx = Context(run_dir=base, settings=settings, python=PYTHON, budget=Budget({"a5": 0}, time.time()+1200),
                  log=lambda m: None, workers=2)
    p = problem.load(ROOT / "data/problems" / slug)
    levels = knobs(slug, kind)
    for index in DRAWS:
        cases, info = a5.draw_suite(p, None, ctx, kind, draw=index, write=False, knobs=levels)
        quality = info.get("quality", {})
        print(slug, side, kind, index, len(cases), quality.get("status"), str(info.get("error") or info["problems"])[:240], flush=True)
        (base / "a5_private" / f"check-{kind}-{index}.json").write_text(json.dumps(info, indent=2))
        if len(cases) == len(levels) and quality.get("status") == "pass":
            target.write_text(json.dumps({"cases":[c.to_dict() for c in cases], "info":info}, indent=2))
            return
    return job


def main():
    os.environ["FORA_REGISTRY"] = str(OLD / "registry")
    jobs = [(s, f, k) for s in PROBLEMS for f in config.SIDES for k in (VALIDATION, ADV_VALIDATION)]
    if (NEW / "frozen.json").exists():
        raise SystemExit("Already frozen")
    for job in jobs:
        prepare(*job)
    with ThreadPoolExecutor(4) as pool:
        missing = [j for j in pool.map(draw, jobs) if j]
    if missing:
        raise SystemExit(f"Missing batches {missing}")


if __name__ == "__main__":
    main()
