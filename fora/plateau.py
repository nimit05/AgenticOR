"""What to do with unused search budget when an A3 search stops early (improvement item: unused budget).

Standard library only. `assess` reads an evolve job's result.json; `decide` returns one of
    restart  the search had signal but plateaued (or used its iterations) with time and calls left: start again
             from the best program with a new seed, at the level not yet tried (strategy) or, if every level
             ran, at the components level;
    harder   every feasible program tied the seed exactly: the training cases do not discriminate between
             solvers, so a restart on the same cases would repeat that; generate harder TRAIN cases from A6's
             generator (no model call) and restart on them;
    stop     the search used its window, the calls are spent, the restarts are used up, too little time is
             left for a useful restart, or there is no signal and no way to get harder cases. With a large
             share of the window left, the spare time goes to selection (one more rerun per contender).
Every decision is recorded with its reason (state "search_decisions" and the history).
"""

from __future__ import annotations

MIN_CALLS = 3  # a restart needs at least a few children
TIE = 1e-9


def assess(result: dict | None) -> dict:
    """Facts from an evolve result.json."""
    result = result if isinstance(result, dict) else {}
    phases = [p for p in result.get("phases") or [] if not p.get("skipped")]
    seed_metrics = (result.get("seed") or {}).get("metrics") or {}
    seed = seed_metrics.get("combined_score")
    programs = [p for p in result.get("programs") or [] if isinstance(p, dict)]
    full = [p.get("metrics") or {} for p in programs if not (p.get("metrics") or {}).get("screened_out")]
    feasible = [m.get("combined_score") for m in full if m.get("feasible") == 1.0
                and isinstance(m.get("combined_score"), (int, float))]
    best = max((m.get("combined_score") for m in full if isinstance(m.get("combined_score"), (int, float))),
               default=seed)
    children = sum(int(p.get("children") or 0) for p in phases)
    seconds = sum(float(p.get("seconds") or 0.0) for p in phases)
    return {
        "status": result.get("status"), "stop": phases[-1].get("stop") if phases else None,
        "levels": [p.get("name") for p in phases], "seed": seed, "best": best,
        "gain": (best - seed) if isinstance(best, (int, float)) and isinstance(seed, (int, float)) else 0.0,
        "flat": isinstance(seed, (int, float)) and len(feasible) > 1 and all(abs(v - seed) <= TIE for v in feasible),
        "evaluated": int(result.get("evaluated") or 0), "children": children,
        "screened_out": sum(1 for p in programs if (p.get("metrics") or {}).get("screened_out")),
        "per_child_s": seconds / children if children else None, "seconds": seconds,
        "calls": int(result.get("calls") or 0), "seed_time_share": seed_metrics.get("time_share"),
    }


def decide(info: dict, *, left_s: float, window_s: float, calls_left: int, restarts: int, max_restarts: int,
           patience: int, iterations: int, harder_possible: bool, harder_done: bool) -> dict:
    """The decision for an A3 search that just ended (see the module docstring)."""
    def stop(why: str, spare: bool = False) -> dict:
        if spare and window_s > 0 and left_s >= 0.25 * window_s:
            why += f"; {left_s:.0f} s of the search window are left: they go to selection (one more rerun per contender)"
        else:
            spare = False
        return {"action": "stop", "why": why, "spare": spare}

    if info.get("status") in (None, "error") or not info.get("levels"):
        return stop(f"the search did not run to a result (status {info.get('status')})")
    if info.get("stop") == "deadline" or info.get("status") == "partial":
        return stop("the search used its time window")
    if restarts >= max_restarts:
        return stop(f"{restarts} restart(s) made, the limit", spare=True)
    if calls_left < MIN_CALLS:
        return stop(f"{calls_left} model call(s) left (a restart needs {MIN_CALLS})", spare=True)
    per_child = info.get("per_child_s") or 60.0
    probes = MIN_CALLS if info.get("stop") == "flat" else max(MIN_CALLS, patience)
    need = per_child * probes + 60.0
    if left_s < need:
        return stop(f"{left_s:.0f} s left; a useful restart needs about {need:.0f} s "
                    f"({per_child:.0f} s per child x {probes})")
    count = max(2 * patience, iterations - int(info.get("children") or 0))
    count = max(1, min(count, calls_left))
    if info.get("flat"):
        share = info.get("seed_time_share")
        detail = (f"every feasible program scored exactly the seed's {info['seed']:.6f}"
                  + (f" (the seed uses {100 * share:.1f}% of the time limit)" if isinstance(share, (int, float)) else ""))
        if harder_possible and not harder_done:
            return {"action": "harder", "iterations": count, "level": None,
                    "why": f"{detail}: the training cases do not discriminate between solvers; restarting on harder "
                           f"TRAIN cases from A6's generator with {count} iterations ({left_s:.0f} s, {calls_left} calls left)"}
        return stop(f"{detail}: no signal" + (" even on harder cases" if harder_done else
                                             " and no generator for harder cases"), spare=True)
    tried = set(info.get("levels") or [])
    level = "components" if "strategy" in tried else "strategy"
    return {"action": "restart", "iterations": count, "level": level,
            "why": (f"stopped ({info.get('stop')}) at {info.get('best') or 0:.6f}, gain {info.get('gain', 0.0):.6f} over "
                    f"its seed, with {left_s:.0f} s and {calls_left} calls left: restarting from the best program "
                    f"with a new seed at the {level} level ({count} iterations)")}
