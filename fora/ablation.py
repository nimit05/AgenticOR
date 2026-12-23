"""Timed development comparisons of solver variants (implementation plan task 11: adaptive operator selection against
the same operators with fixed weights; plan task 13 extends it to the five-variant ablation). Standard library only.

A comparison runs every variant on the SAME development cases with the same limits (equal time: each case's
time_limit), the same seed schedule and the engine's resource caps (fora.engine: 2 threads, 4 GB, 1,024 files, the
16 MiB answer), through fora.selection.measure: round 0 with no seed (the released call), then one round per seed of
`seeds` for every variant whose solve() takes one, the order of the variants alternating by round and unmeasured rows
(host sleep, checker error, a runner failure) rerun for every variant under identical limits. Every run is a
DEVELOPMENT program (fora.alns.develop), so an ALNS solver's ALNS_STATS are read after it answered; nothing here is ever
released, replayed at C5 or packaged.

A variant is {"body": solver body, "strengthening": optional A4 module, "overrides": optional ALNS_CONFIG update
(fora.alns.configured)}: the unchanged parent, the same body with fixed weights ({"adaptive": False}), the ALNS
search, and later a relaxation or a hybrid body. compare() reports per variant the feasibility rate, the time to the
first feasible answer (from ALNS_STATS, else the solver's FORA_PROGRESS line) apart from the improvement after it, the
objectives per case, the worst case, runtime, memory, output size and the moves by operator; and per variant against
the baseline the matched official scores (fora.types.score, the baseline's objective as reference) over every
(round, case) both measured, wins and losses, feasibility only one of them reached and the difference in time to
first feasible. adaptive_vs_fixed() is the plan task 11 comparison.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from fora import alns, engine
from fora.types import Case, Report, RunResult, score

VERSION = 1


def program(variant: dict, seed: int | None = None) -> str:
    """The development program of one variant: engine.compose(body, strengthening), its ALNS_CONFIG overrides, the
    seed through the loader (engine.seeded) and the diagnostics tail (fora.alns.develop)."""
    source = engine.compose(variant["body"], variant.get("strengthening"))
    source = alns.configured(source, variant.get("overrides"))
    return alns.develop(engine.seeded(source, seed))


def _takes_seed(body: str) -> bool:
    from fora.selection import takes_seed

    return takes_seed(body)


def _first(row: RunResult, stats: dict | None) -> float | None:
    if stats and stats.get("first_feasible_s") is not None:
        return stats["first_feasible_s"]
    return row.first_feasible_s


def _row(name: str, k: int, seed: int | None, row: RunResult, direction: str) -> dict:
    stats = alns.diagnostics_of(row)
    record = alns.case_record(row, stats, direction) if stats else {}
    return {"variant": name, "round": k, "seed": seed, "case": row.case, "status": row.status, "measured": row.measured,
            "objective": row.objective if row.ok else None, "seconds": row.seconds, "limit": row.limit,
            "peak_mb": row.peak_mb, "output_bytes": row.output_bytes, "first_feasible_s": _first(row, stats),
            "first_objective": record.get("first_objective"), "improvement": record.get("improvement"),
            "improvement_s": record.get("improvement_s"), "moves": record.get("moves"),
            "operators": record.get("operators") or {}}


def _stats(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "min": None, "max": None, "n": 0}
    return {"mean": round(sum(values) / len(values), 6), "min": min(values), "max": max(values), "n": len(values)}


def _summary(rows: list[dict]) -> dict:
    measured = [r for r in rows if r["measured"]]
    feasible = [r for r in measured if r["objective"] is not None]
    objectives: dict[str, list[float]] = {}
    for r in feasible:
        objectives.setdefault(r["case"], []).append(r["objective"])
    operators = alns.summarize([{"operators": r["operators"]} for r in rows])["operators"]
    return {"runs": len(rows), "measured": len(measured), "feasible": len(feasible),
            "feasibility_rate": round(len(feasible) / len(measured), 6) if measured else None,
            "first_feasible_s": _stats([r["first_feasible_s"] for r in feasible if r["first_feasible_s"] is not None])
            | {"missing": len(feasible) - sum(1 for r in feasible if r["first_feasible_s"] is not None)},
            "improvement": _stats([r["improvement"] for r in feasible if r["improvement"] is not None]),
            "objectives": objectives, "seconds": _stats([float(r["seconds"]) for r in measured]),
            "peak_mb": max((r["peak_mb"] for r in measured if r["peak_mb"] is not None), default=None),
            "output_bytes": max((r["output_bytes"] for r in measured if r["output_bytes"] is not None), default=None),
            "moves": sum(int(r["moves"] or 0) for r in rows), "operators": operators}


def _paired(mine: list[dict], base: list[dict], direction: str) -> dict:
    """The variant against the baseline on every (round, case) both measured."""
    theirs = {(r["round"], r["case"]): r for r in base}
    scores, firsts, only_mine, only_theirs, both_failed, worst = [], [], [], [], 0, None
    for r in mine:
        b = theirs.get((r["round"], r["case"]))
        if b is None or not (r["measured"] and b["measured"]):
            continue
        where = f"{r['case']}#{r['round']}"
        if r["objective"] is None and b["objective"] is None:
            both_failed += 1
            continue
        if b["objective"] is None:
            only_mine.append(where)
            continue
        if r["objective"] is None:
            only_theirs.append(where)
            worst = 0.0
            continue
        value = score(r["objective"], b["objective"], direction)
        scores.append(value)
        worst = value if worst is None else min(worst, value)
        if r["first_feasible_s"] is not None and b["first_feasible_s"] is not None:
            firsts.append(r["first_feasible_s"] - b["first_feasible_s"])
    return {"pairs": len(scores), "mean_score": round(sum(scores) / len(scores), 6) if scores else None,
            "wins": sum(1 for v in scores if v > 1.0), "losses": sum(1 for v in scores if v < 1.0),
            "ties": sum(1 for v in scores if v == 1.0), "worst_score": worst,
            "feasible_only_here": only_mine, "feasible_only_baseline": only_theirs, "both_failed": both_failed,
            "first_feasible_delta_s": _stats(firsts)}


def compare(variants: dict[str, dict], cases: list[Case], *, slug: str, python: str, checker: str | None,
            direction: str, baseline: str, seeds=(), retries: int = 1, workers: int = 1, keep=None,
            label: str = "ablation", evaluate: Callable = engine.evaluate) -> dict:
    """Run `variants` (name -> variant) on `cases` under equal limits, seeds and caps (module docstring) and compare
    each with `baseline`. `seeds`: the repeat rounds' seeds (fora.strategy.seed_schedule's variant seeds); `keep`: a
    folder for the answers and logs (<keep>/<variant>/<round>/); `evaluate`: engine.evaluate (tests pass a fake).
    Returns {"version", "baseline", "direction", "cases", "limits", "seeds", "caps", "variants", "rows", "summary",
    "paired", "order", "retried", "incomplete", "attempts"}."""
    from fora import selection

    if baseline not in variants:
        raise ValueError(f"the baseline {baseline!r} is not one of the variants {sorted(variants)}")
    names = list(variants)
    schedule = [None] + [int(s) for s in seeds]
    seeded = {n: _takes_seed(variants[n]["body"]) for n in names}

    def run(name: str, batch: list[Case], tag: str, k: int | None) -> Report:
        seed = schedule[k] if k else None
        folder = Path(keep) / name / tag if keep is not None else None
        return evaluate(program(variants[name], seed), batch, slug=slug, python=python, checker=checker,
                        workers=workers, keep=folder)

    measured = selection.measure(names, list(cases), list(cases), run, rounds=len(schedule) - 1,
                                 retries=retries, seeded=seeded, label=label)
    rows: dict[str, list[dict]] = {n: [] for n in names}
    for name in names:
        for k, report in enumerate(measured["runs"][name]):
            seed = schedule[k] if k and seeded[name] else None
            rows[name] += [_row(name, k, seed, r, direction) for r in report.results]
    return {"version": VERSION, "baseline": baseline, "direction": direction, "cases": [c.name for c in cases],
            "limits": {c.name: c.time_limit for c in cases}, "seeds": schedule,
            "caps": {"memory_mb": engine.MEMORY_MB, "threads": 2, "open_files": engine.MAX_OPEN_FILES,
                     "answer_bytes": engine.MAX_SOLUTION_BYTES, "workers": int(workers)},
            "variants": {n: {"overrides": variants[n].get("overrides"), "seeded": seeded[n],
                             "strengthening": bool(variants[n].get("strengthening")),
                             "layout": {k: v for k, v in alns.layout(variants[n]["body"]).items()
                                        if k in ("ok", "operators", "control")}} for n in names},
            "rows": [r for n in names for r in rows[n]],
            "summary": {n: _summary(rows[n]) for n in names},
            "paired": {n: _paired(rows[n], rows[baseline], direction) for n in names if n != baseline},
            "order": measured["order"], "retried": measured["retried"], "incomplete": measured["incomplete"],
            "attempts": measured["attempts"]}


ADAPTIVE, FIXED = "adaptive", "fixed"


def adaptive_vs_fixed(body: str, cases: list[Case], *, slug: str, python: str, checker: str | None, direction: str,
                      seeds=(), strengthening: str | None = None, fixed_weights: str = "initial", retries: int = 1,
                      workers: int = 1, keep=None, evaluate: Callable = engine.evaluate) -> dict:
    """Plan task 11: adaptive operator selection against the same operators with fixed weights, the same body under
    equal time, inputs, seeds and caps; the fixed variant is the baseline. `fixed_weights`: "initial" (the body's own
    initial weights, never updated) or "equal" (every operator at 1.0: the equal-weight control). Raises ValueError
    when the body has no readable ALNS layout (fora.alns.layout). compare()'s result, plus "question"."""
    found = alns.layout(body)
    if found["config"] is None or not found["operators"]:
        raise ValueError("no readable ALNS_CONFIG with operator weights: " + "; ".join(found["problems"][:3]))
    fixed = {"adaptive": False}
    if fixed_weights == "equal":
        fixed |= alns.equal_weights(body) or {}
    elif fixed_weights != "initial":
        raise ValueError('fixed_weights must be "initial" or "equal"')
    variants = {ADAPTIVE: {"body": body, "strengthening": strengthening, "overrides": {"adaptive": True}},
                FIXED: {"body": body, "strengthening": strengthening, "overrides": fixed}}
    result = compare(variants, cases, slug=slug, python=python, checker=checker, direction=direction, baseline=FIXED,
                     seeds=seeds, retries=retries, workers=workers, keep=keep, label="alns-vs-fixed", evaluate=evaluate)
    result["question"] = ("Does adaptive operator selection repay its overhead against the same operators with fixed "
                          f"({fixed_weights}) weights under equal time?")
    return result
