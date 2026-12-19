"""Toy 0/1 knapsack solver body (test fixture): a HiGHS MIP with a root cutting-plane loop that follows
the MIP solver contract (VARIABLES, export_model, to_variables, separate() hook)."""
import time

import highspy
import numpy as np

VARIABLES = "x[i]: item with id i is chosen (binary)"


def export_model(instance):
    items = instance["items"]
    return {
        "sense": "maximize",
        "objective": {f"x[{it['id']}]": float(it["value"]) for it in items},
        "constant": 0.0,
        "variables": {f"x[{it['id']}]": [0, 1, "I"] for it in items},
        "constraints": [[{f"x[{it['id']}]": float(it["weight"]) for it in items}, None, float(instance["capacity"])]],
    }


def to_variables(instance, solution):
    chosen = set(solution.get("chosen") or [])
    return {f"x[{it['id']}]": 1.0 if it["id"] in chosen else 0.0 for it in instance["items"]}


def _greedy(instance):
    chosen, weight = [], 0
    for it in sorted(instance["items"], key=lambda it: -it["value"] / max(it["weight"], 1e-9)):
        if weight + it["weight"] <= instance["capacity"]:
            chosen.append(it["id"])
            weight += it["weight"]
    return chosen


def _value(instance, chosen):
    values = {it["id"]: it["value"] for it in instance["items"]}
    return float(sum(values[i] for i in chosen))


def _feasible(instance, chosen):
    weights = {it["id"]: it["weight"] for it in instance["items"]}
    return (len(set(chosen)) == len(chosen) and all(i in weights for i in chosen)
            and sum(weights[i] for i in chosen) <= instance["capacity"])


def _mip(instance, deadline):
    model = export_model(instance)
    names = list(model["variables"])
    index = {v: i for i, v in enumerate(names)}
    n = len(names)
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    inf = highspy.kHighsInf
    h.addVars(n, np.zeros(n), np.ones(n))
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array([model["objective"][v] for v in names]))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    def add(coefs, lo, hi):
        idx = np.array([index[v] for v in coefs], dtype=np.int32)
        h.addRow(-inf if lo is None else lo, inf if hi is None else hi, len(idx), idx,
                 np.array([coefs[v] for v in coefs], dtype=float))

    for coefs, lo, hi in model["constraints"]:
        add(coefs, lo, hi)
    # EVOLVE-BLOCK-START
    rounds = 3
    cut_share = 0.3
    # EVOLVE-BLOCK-END
    cut_end = time.monotonic() + cut_share * max(0.0, deadline - time.monotonic())
    h.setOptionValue("time_limit", max(0.1, deadline - time.monotonic()))
    h.run()
    for r in range(rounds):
        if time.monotonic() > cut_end or h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            break
        point = dict(zip(names, h.getSolution().col_value))
        try:
            cuts = separate(instance, point, r)
        except Exception:
            break
        added = 0
        for coefs, sense, rhs, _family in cuts or []:
            if any(v not in index for v in coefs):
                continue
            add(coefs, rhs if sense in (">=", "==") else None, rhs if sense in ("<=", "==") else None)
            added += 1
        if not added:
            break
        h.setOptionValue("time_limit", max(0.1, deadline - time.monotonic()))
        h.run()
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * n))
    h.setOptionValue("time_limit", max(0.1, deadline - time.monotonic()))
    h.run()
    values = h.getSolution().col_value
    return [int(v[2:-1]) for v, x in zip(names, values) if x > 0.5]


def solve(instance, time_limit_s):
    start = time.monotonic()
    deadline = start + max(0.5, time_limit_s - max(3, 0.15 * time_limit_s))
    best = _greedy(instance)
    try:
        chosen = _mip(instance, deadline)
        if _feasible(instance, chosen) and _value(instance, chosen) >= _value(instance, best):
            best = chosen
    except Exception:
        pass
    return {"objective_value": _value(instance, best), "chosen": sorted(best)}
