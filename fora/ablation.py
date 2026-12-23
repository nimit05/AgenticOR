"""Timed development comparisons of solver variants (implementation plan task 11: adaptive operator selection against
the same operators with fixed weights; plan task 13: the five-variant ablation, five()). Standard library only.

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

Plan task 13, the five-variant development ablation (five_variants, five, contributions):

  variant      what changes relative to the same parent          question (QUESTIONS)
  parent       nothing                                           the baseline under identical limits
  fixed        the ALNS body's operators, fixed weights          "moves": do the new moves help? (fixed vs parent)
  alns         adaptive operator weights and restarts            "adaptation": does adaptation repay its overhead?
                                                                 (alns vs fixed)
  relaxation   prices, subproblems and feasible recovery (R)     "pricing": does pricing improve the feasible objective
                                                                 or the time to feasibility? (relaxation vs parent)
  hybrid       price-guided ALNS (HR)                            "combination": does combining them beat the stronger
                                                                 individual method? (hybrid vs the stronger of alns
                                                                 and relaxation against the parent)

When HR differs from the standalone ALNS body, also run HR with just pricing disabled. A gain must survive
this control and include actual priced moves. An incomplete study or a hidden hybrid failure cannot qualify HR.

fixed and alns run the unpriced ALNS body (A3's best or the parent with a valid ALNS layout; a hybrid body's pricing
switched off when no separate one exists) with ALNS_CONFIG overrides; every variant runs the same DEVELOPMENT cases
(development_only refuses validation, adversarial-validation and sealed stress cases and any case of a scored A5 suite:
the ablation never sees an opened comparison) with the seed schedule of [strategy] (round 0 without a seed, then one
round per seed), one time limit per case and the engine's caps. Each question compares its two variants on every
(round, case) both measured: matched scores, wins, losses, the worst case, feasibility reached by only one, the
difference in time to the first feasible answer, and a verdict ("helps", "hurts", "no measurable difference",
"unmeasured", "unavailable"). gaps(): the gap to an independently proven optimum on cases that have one (A5's tiny
cases), and the gap to a solver-reported bound only for a variant whose decomposition claims were PROVED (otherwise
"guidance only"). frozen(): the digest that freezes a line's ablation and its nominee before independent validation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import hashlib
import json
import math
import time

from fora import alns, engine, relaxation
from fora.types import ADV_VALIDATION, STRESS, VALIDATION, BudgetExceeded, Case, Report, RunResult, score

VERSION = 2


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
            "operators": record.get("operators") or {}, "bound": (stats or {}).get("bound"),
            **({"pricing": record["pricing"]} if record.get("pricing") else {})}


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
    used = alns.summarize([{"operators": r["operators"], **({"pricing": r["pricing"]} if r.get("pricing") else {})}
                           for r in rows])
    operators = used["operators"]
    return {"runs": len(rows), "measured": len(measured), "feasible": len(feasible),
            "feasibility_rate": round(len(feasible) / len(measured), 6) if measured else None,
            "first_feasible_s": _stats([r["first_feasible_s"] for r in feasible if r["first_feasible_s"] is not None])
            | {"missing": len(feasible) - sum(1 for r in feasible if r["first_feasible_s"] is not None)},
            "improvement": _stats([r["improvement"] for r in feasible if r["improvement"] is not None]),
            "objectives": objectives, "distribution": {case: _spread(values) for case, values in objectives.items()},
            "seconds": _stats([float(r["seconds"]) for r in measured]),
            "peak_mb": max((r["peak_mb"] for r in measured if r["peak_mb"] is not None), default=None),
            "output_bytes": max((r["output_bytes"] for r in measured if r["output_bytes"] is not None), default=None),
            "moves": sum(int(r["moves"] or 0) for r in rows), "operators": operators,
            **({"pricing": used["pricing"]} if used.get("pricing") else {})}


def _spread(values: list[float]) -> dict:
    """The objective distribution of one case over the rounds: min, median, max, n."""
    ordered = sorted(values)
    n = len(ordered)
    middle = ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2
    return {"min": ordered[0], "median": round(middle, 9), "max": ordered[-1], "n": n}


def _paired(mine: list[dict], base: list[dict], direction: str) -> dict:
    """The variant against the baseline on every (round, case) both measured."""
    theirs = {(r["round"], r["case"]): r for r in base}
    scores, firsts, only_mine, only_theirs, both_failed, worst, where_worst = [], [], [], [], 0, None, None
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
            worst, where_worst = 0.0, where
            continue
        value = score(r["objective"], b["objective"], direction)
        scores.append(value)
        if worst is None or value < worst:
            worst, where_worst = value, where
        if r["first_feasible_s"] is not None and b["first_feasible_s"] is not None:
            firsts.append(r["first_feasible_s"] - b["first_feasible_s"])
    return {"pairs": len(scores), "mean_score": round(sum(scores) / len(scores), 6) if scores else None,
            "wins": sum(1 for v in scores if v > 1.0), "losses": sum(1 for v in scores if v < 1.0),
            "ties": sum(1 for v in scores if v == 1.0), "worst_score": worst, "worst_case": where_worst,
            "feasible_only_here": only_mine, "feasible_only_baseline": only_theirs, "both_failed": both_failed,
            "first_feasible_delta_s": _stats(firsts)}


def compare(variants: dict[str, dict], cases: list[Case], *, slug: str, python: str, checker: str | None,
            direction: str, baseline: str, seeds=(), retries: int = 1, workers: int = 1, keep=None,
            label: str = "ablation", evaluate: Callable = engine.evaluate, deadline: float | None = None) -> dict:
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
        if deadline is not None and time.time() >= deadline:
            raise BudgetExceeded(f"ablation deadline before {name} {tag}")
        seed = schedule[k] if k else None
        folder = Path(keep) / name / tag if keep is not None else None
        report = evaluate(program(variants[name], seed), batch, slug=slug, python=python, checker=checker,
                          workers=workers, keep=folder, **({"deadline": deadline} if deadline is not None else {}))
        if deadline is not None and time.time() >= deadline:
            raise BudgetExceeded(f"ablation deadline during {name} {tag}")
        return report

    measured = selection.measure(names, list(cases), list(cases), run, rounds=len(schedule) - 1,
                                 retries=retries, seeded=seeded, label=label, propagate_budget=True)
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
            "attempts": measured["attempts"], "superseded": measured["superseded"]}


ADAPTIVE, FIXED = "adaptive", "fixed"


def adaptive_vs_fixed(body: str, cases: list[Case], *, slug: str, python: str, checker: str | None, direction: str,
                      seeds=(), strengthening: str | None = None, fixed_weights: str = "initial", retries: int = 1,
                      workers: int = 1, keep=None, evaluate: Callable = engine.evaluate,
                      deadline: float | None = None) -> dict:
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
                     seeds=seeds, retries=retries, workers=workers, keep=keep, label="alns-vs-fixed", evaluate=evaluate,
                     deadline=deadline)
    result["question"] = ("Does adaptive operator selection repay its overhead against the same operators with fixed "
                          f"({fixed_weights}) weights under equal time?")
    return result


# ------------------------------------------------------------------------------ plan task 13: five variants

PARENT, ALNS, RELAXATION, HYBRID = "parent", "alns", "relaxation", "hybrid"
FIVE = (PARENT, FIXED, ALNS, RELAXATION, HYBRID)
PRICE_OFF = "hybrid_unpriced"
STRONGER = "stronger"  # the stronger of alns and relaxation against the parent (the combination's reference)
QUESTIONS = {
    "moves": (FIXED, PARENT, "Do the new moves help? (the same operators with fixed weights against the parent)"),
    "adaptation": (ALNS, FIXED, "Does adaptation repay its overhead? (adaptive weights and restarts against fixed "
                                "weights)"),
    "pricing": (RELAXATION, PARENT, "Does pricing improve the feasible objective or the time to feasibility? "
                                    "(prices, subproblems and recovery against the parent)"),
    "combination": (HYBRID, STRONGER, "Does combining them beat the stronger individual method? (price-guided ALNS "
                                      "against the stronger of ALNS and relaxation)"),
}
SCORED = (VALIDATION, ADV_VALIDATION, STRESS)  # never in a development ablation


def development_only(cases: list[Case]) -> list[Case]:
    """The cases unchanged when every one is a development case; ValueError naming the first that is not: a validation,
    adversarial-validation or sealed stress case, or any case of a scored A5 suite (expected "suite_id"). The ablation
    selects nominees on development evidence only and never runs on an opened comparison (plan task 13)."""
    for case in cases:
        if case.kind in SCORED or (case.expected or {}).get("suite_id"):
            raise ValueError(f"the development ablation runs development cases only: {case.name} is a {case.kind} case"
                             + (" of a scored suite" if (case.expected or {}).get("suite_id") else "")
                             + " (scored and sealed suites are opened only by the common comparison)")
    return list(cases)


def five_variants(parent: dict, *, alns_body: dict | None = None, relaxation: dict | None = None,
                  hybrid: dict | None = None) -> tuple[dict, dict]:
    """The five development variants of one parent (module docstring) as compare() variants, and {name: why} for each
    one that cannot run. Each argument is {"body", "strengthening"?, "bound_verified"?: the variant's decomposition
    claims were proved}; `alns_body` is the tested unpriced ALNS (its pricing, if any, switched off; without it the
    hybrid's own body with pricing off stands in, labelled so)."""
    variants: dict[str, dict] = {PARENT: {"body": parent["body"], "strengthening": parent.get("strengthening")}}
    missing: dict[str, str] = {}
    source, label = alns_body, "the tested unpriced ALNS body"
    if source is not None and not alns.layout(source["body"])["ok"]:
        missing[ALNS] = "the ALNS body has no valid ALNS layout: " + "; ".join(alns.layout(source["body"])["problems"][:2])
        source = None
    if source is None and hybrid is not None and alns.layout(hybrid["body"])["pricing"]:
        source, label = hybrid, "the hybrid's body with pricing switched off (no separate ALNS body)"
    if source is not None:
        off = alns.unpriced(source["body"])
        for name, adaptive in ((FIXED, False), (ALNS, True)):
            variants[name] = {"body": source["body"], "strengthening": source.get("strengthening"),
                              "overrides": {"adaptive": adaptive} | off, "from": label}
        missing.pop(ALNS, None)
    else:
        why = missing.get(ALNS) or "no body with a valid ALNS layout (neither A3's best nor the parent)"
        missing[FIXED] = missing[ALNS] = why
    if relaxation is not None:
        variants[RELAXATION] = {"body": relaxation["body"], "strengthening": relaxation.get("strengthening"),
                                "bound_verified": bool(relaxation.get("bound_verified"))}
    else:
        missing[RELAXATION] = "no relaxation with recovery (variant R) was built"
    if hybrid is not None:
        found = alns.layout(hybrid["body"], priced=True)
        if found["ok"]:
            variants[HYBRID] = {"body": hybrid["body"], "strengthening": hybrid.get("strengthening"),
                                "bound_verified": bool(hybrid.get("bound_verified"))}
            # Reuse ALNS only when it executes the same code and the only changed setting is pricing.
            if (source is None or source["body"] != hybrid["body"]
                    or source.get("strengthening") != hybrid.get("strengthening") or not found["config"]["adaptive"]):
                variants[PRICE_OFF] = {"body": hybrid["body"], "strengthening": hybrid.get("strengthening"),
                                       "overrides": alns.unpriced(hybrid["body"]), "from": "HR with pricing disabled"}
        else:
            missing[HYBRID] = "the hybrid breaks the priced ALNS layout: " + "; ".join(found["problems"][:2])
    else:
        missing[HYBRID] = "no hybrid (variant HR) was built"
    return variants, missing


def verdict(paired: dict, margin: float = 0.0) -> str:
    """"helps", "hurts", "no measurable difference" or "unmeasured" from one matched comparison (_paired): helps when the
    variant reached feasibility where the other did not (and never the reverse), or its mean matched score is above 1
    + margin with more wins than losses; hurts in the mirror cases."""
    mine, theirs = paired.get("feasible_only_here") or [], paired.get("feasible_only_baseline") or []
    if not paired.get("pairs") and not mine and not theirs:
        return "unmeasured"
    if mine and not theirs:
        return "helps"
    if theirs and not mine:
        return "hurts"
    mean = paired.get("mean_score")
    if mean is not None and mean > 1.0 + margin and paired["wins"] > paired["losses"]:
        return "helps"
    if mean is not None and mean < 1.0 - margin and paired["losses"] > paired["wins"]:
        return "hurts"
    return "no measurable difference"


def _rank(paired: dict) -> tuple:
    return (len(paired.get("feasible_only_here") or []) - len(paired.get("feasible_only_baseline") or []),
            paired.get("mean_score") or 0.0, paired.get("wins", 0) - paired.get("losses", 0))


def _combination(result: dict, rows: dict[str, list], answer: dict, margin: float) -> dict:
    """Require complete matched evidence and a pricing-off control for the exact HR body."""
    from fora.selection import SOLVER_FAILURE

    variants = result.get("variants") or {}
    control = PRICE_OFF if PRICE_OFF in variants else ALNS
    hr, off = variants.get(HYBRID) or {}, variants.get(control) or {}
    cases, seeds = result.get("cases") or [], result.get("seeds") or []
    expected = {(k, case) for k in range(len(seeds)) for case in cases}

    def unavailable(reason: str) -> dict:
        return answer | {"verdict": "unmeasured", "why": reason}

    if not expected or result.get("incomplete") or len(expected) != len(cases) * len(seeds):
        return unavailable("incomplete or duplicate case/round measurements")
    for name in dict.fromkeys((*FIVE, control)):
        observed = rows.get(name, [])
        if (len(observed) != len(expected)
                or {(r["round"], r["case"]) for r in observed if r["measured"]} != expected
                or any(r["seed"] != (seeds[r["round"]] if variants[name]["seeded"] else None) for r in observed)):
            return unavailable(f"missing matched case/round for {name}")
    if any(a["contender"] == HYBRID and a["cause"] == SOLVER_FAILURE for a in result.get("attempts", [])):
        return unavailable("a hybrid solver failure was observed, including retries")
    if result.get("superseded"):
        return unavailable("a group retry superseded a solver failure")
    if (not hr.get("source_sha256") or hr["source_sha256"] != off.get("source_sha256")
            or ((off.get("overrides") or {}).get("pricing") or {}).get("enabled") is not False):
        return unavailable("missing same-body pricing-off control")
    names = set(hr.get("priced") or [])

    def attempted(row: dict) -> bool:
        return any((row["operators"].get(n) or {}).get("attempted", 0) > 0 for n in names)

    if any((r.get("pricing") or {}).get("enabled") is not False or attempted(r) for r in rows[control]):
        return unavailable("pricing-off control did not demonstrate unpriced search")
    active = []
    for r in rows[HYBRID]:
        p = r.get("pricing") or {}
        if (p.get("enabled") and p.get("refreshes") and not p.get("fallback") and not p.get("failures")
                and attempted(r)):
            active.append(r)
    if not active:
        return unavailable("no successful price refresh and priced operator use")
    paired = _paired(rows[HYBRID], rows[control], result["direction"])
    used = _paired(active, rows[control], result["direction"])
    answer = answer | {"pricing_control": control, "pricing_pairs": paired, "priced_runs": len(active)}
    if answer["verdict"] == "helps" and (verdict(paired, margin) != "helps" or verdict(used, margin) != "helps"):
        return answer | {"verdict": "no measurable difference", "why": "gain did not survive the pricing-off control"}
    return answer


def contributions(result: dict, *, margin: float = 0.0) -> dict:
    """Each method's contribution apart (QUESTIONS), from compare()'s rows: {question: {"question", "variant",
    "against", "verdict", "pairs", "mean_score", "wins", "losses", "ties", "worst_score", "worst_case",
    "feasible_only_here", "feasible_only_baseline", "first_feasible_delta_s"}} or {"verdict": "unavailable", "why"}.
    The combination is measured against the stronger of alns and relaxation (the one better against the parent)."""
    direction = result["direction"]
    rows: dict[str, list] = {}
    for row in result["rows"]:
        rows.setdefault(row["variant"], []).append(row)
    out = {}
    stronger = None
    if PARENT in rows:
        ranked = sorted((n for n in (ALNS, RELAXATION) if n in rows),
                        key=lambda n: _rank(_paired(rows[n], rows[PARENT], direction)), reverse=True)
        stronger = ranked[0] if ranked else None
    for key, (variant, against, question) in QUESTIONS.items():
        target = stronger if against == STRONGER else against
        if variant not in rows or target not in rows:
            absent = [n for n in (variant, target if target else "alns or relaxation") if n not in rows]
            out[key] = {"question": question, "variant": variant, "against": target or against,
                        "verdict": "unavailable", "why": f"{', '.join(map(str, absent))} did not run"}
            continue
        paired = _paired(rows[variant], rows[target], direction)
        out[key] = {"question": question, "variant": variant, "against": target, "verdict": verdict(paired, margin)} \
            | paired
        if key == "combination":
            out[key] = _combination(result, rows, out[key], margin)
    return out


def gaps(result: dict, cases: list[Case], variants: dict) -> dict:
    """Verified gaps per variant: "optimum" against an independently proven optimum on the cases that carry one (case
    expected "objective" with "feasible" true: A5's tiny cases), and "bound" against the bound a solver reports in its
    ALNS_STATS, only for a proved claim and independently known optimum. A reported value on the wrong side of a
    feasible cost or optimum is invalid even with a general proof. Other values are guidance only."""
    direction = result["direction"]
    optima = {c.name: float(c.expected["objective"]) for c in cases
              if (c.expected or {}).get("feasible") is True and type(c.expected.get("objective")) in (int, float)
              and math.isfinite(c.expected["objective"])}

    def gap(value: float, reference: float) -> float:
        loss = (reference - value) if direction == "maximize" else (value - reference)
        return round(loss / max(abs(reference), 1e-9), 9)

    out = {}
    for name, spec in variants.items():
        mine = [r for r in result["rows"] if r["variant"] == name and r["measured"] and r["objective"] is not None]
        found = [gap(r["objective"], optima[r["case"]]) for r in mine if r["case"] in optima]
        bounds, invalid, guidance = [], [], 0
        for r in mine:
            bound = r.get("bound")
            if bound is None:
                continue
            optimum = optima.get(r["case"])
            refs = [r["objective"]] + ([optimum] if optimum is not None else [])
            if not math.isfinite(bound) or not all(
                    relaxation.at_most(ref, bound) if direction == "maximize" else relaxation.at_most(bound, ref)
                    for ref in refs):
                invalid.append({"case": r["case"], "round": r.get("round"), "bound": bound})
            elif spec.get("bound_verified") and optimum is not None:
                bounds.append(max(0.0, gap(r["objective"], bound)))
            else:
                guidance += 1
        row = {"optimum": _stats(found) | {"cases": sorted({r["case"] for r in mine if r["case"] in optima})}}
        if invalid:
            row["bound"] = {"status": "invalid bound ordering", "invalid": invalid, "n": 0}
        elif bounds:
            row["bound"] = _stats(bounds) | {"status": "verified (proved claims)"}
        elif guidance:
            row["bound"] = {"status": "guidance only: missing proved claim or independent optimum", "n": guidance}
        if guidance:
            row["bound"]["guidance_only"] = guidance
        out[name] = row
    return out


def five(variants: dict, cases: list[Case], *, slug: str, python: str, checker: str | None, direction: str,
         seeds=(), retries: int = 1, workers: int = 1, keep=None, margin: float = 0.0, missing: dict | None = None,
         evaluate: Callable = engine.evaluate, deadline: float | None = None) -> dict:
    """Plan task 13: the five-variant development ablation (five_variants' variants, the parent the baseline) on
    DEVELOPMENT cases only (development_only) with the seed schedule, one limit per case and equal caps; compare()'s
    result plus "contributions" (each method apart), "gaps" (verified gaps), "unavailable" (variants that could not
    run, with why) and "questions"."""
    if PARENT not in variants:
        raise ValueError("the ablation needs the unchanged parent")
    cases = development_only(list(cases))
    runnable = {n: {k: v for k, v in variants[n].items() if k in ("body", "strengthening", "overrides")}
                for n in (*FIVE, PRICE_OFF) if n in variants}
    result = compare(runnable, cases, slug=slug, python=python, checker=checker, direction=direction, baseline=PARENT,
                     seeds=seeds, retries=retries, workers=workers, keep=keep, label="five-variant-ablation",
                     evaluate=evaluate, deadline=deadline)
    for name, spec in runnable.items():
        result["variants"][name]["from"] = variants[name].get("from")
        source = engine.compose(spec["body"], spec.get("strengthening"))
        result["variants"][name]["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    if HYBRID in runnable:
        result["variants"][HYBRID]["priced"] = (alns.layout(runnable[HYBRID]["body"])["pricing"] or {}).get("priced", [])
    result.update(contributions=contributions(result, margin=margin), gaps=gaps(result, cases, variants),
                  unavailable=dict(missing or {}), questions={k: q for k, (_v, _a, q) in QUESTIONS.items()},
                  margin=margin)
    return result


def supports_hybrid(result: dict) -> bool:
    """Recompute the nomination decision from the frozen rows, including all failed attempts."""
    try:
        if result.get("version") != VERSION or not result.get("attempts"):
            return False
        verdicts = contributions(result, margin=result["margin"])
        return (verdicts["combination"]["verdict"] == "helps" and verdicts == result["contributions"]
                and not (result["gaps"][HYBRID].get("bound") or {}).get("invalid"))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, ArithmeticError):
        return False


def digest(result: dict) -> str:
    """Full SHA-256 of an ablation result's canonical JSON (what freezes it)."""
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def frozen(result: dict, nominee: dict | None, *, file: str, time: float) -> dict:
    """The record that freezes a line's development evidence before independent validation (plan task 13): the
    ablation file and its digest, the nominee chosen on it (variant and full SHA-256, or None) and when. Finalize never
    runs an ablation and never tunes again: the nominee's bytes are what the common comparison measures."""
    return {"file": file, "sha256": digest(result), "time": time,
            "nominee": {k: nominee.get(k) for k in ("variant", "sha256", "candidate")} if nominee else None,
            "rule": "nominees are selected on this development evidence and frozen before independent validation; no "
                    "second tuning on the opened comparison (scored suites are never in an ablation)"}
