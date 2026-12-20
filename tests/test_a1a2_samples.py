"""Scripted model material for the A1A2 tests on the toy knapsack fixture (no test cases here).

These are the reply formats the A1 and A2 prompts require; other builders can reuse them to script fake
replies (tests.support.Script):
  a1:plan       as_json({"problem_class", "paper", "queries"})
  a1:formulate  as_json(FORMULATION)
  a1:revise     as_json(FORMULATION + {"responses": [{"finding": "F1", "action", "detail"}]})
  a2:*          a2_reply(code) = ```python block + ```json {"mapping", "notes"}
"""

import copy

from tests.support import as_json, fenced

METHOD_ANSWERS = {
    "applies": "binary choices and one capacity row, as in the challenge",
    "resources": "linear time; feasible immediately at any size",
    "reproducible": "textbook method, no missing details",
    "experiment": "compare with the MIP on the public cases; abandon if more than 5% worse",
    "feasibility": "the empty selection satisfies R1; items are added only while R1 holds, so every step is feasible",
    "anytime": "one sort and one pass, linear after sorting: answers any size in well under a second; nothing runs after",
}

FORMULATION = {
    "problem_class": "0/1 knapsack",
    "requirements": [
        {"id": "R1", "kind": "constraint", "text": "total weight of the chosen items is at most the capacity"},
        {"id": "R2", "kind": "domain", "text": "each item is chosen at most once"},
        {"id": "R3", "kind": "objective", "text": "maximize the total value of the chosen items"},
        {"id": "R4", "kind": "output", "text": "chosen lists item ids; objective_value equals the recomputed value"},
    ],
    "sets": "I: the items",
    "parameters": "w_i weight, v_i value (items[].weight, items[].value); W capacity",
    "variables": [{"name": "x[i]", "domain": "binary", "meaning": "item i is chosen"}],
    "objective": "maximize sum_i v_i x_i",
    "constraints": [{"id": "C1", "name": "capacity", "expression": "sum_i w_i x_i <= W", "enforces": ["R1"]}],
    "output_reconstruction": "chosen = ids with x_i = 1; objective_value = sum of their values",
    "model_kind": "exact",
    "methods": [
        {"rank": 2, "name": "mip-cuts", "family": "mip", "uses_mip": True,
         "plan": "HiGHS MIP through scipy with a root cover-cut loop", **METHOD_ANSWERS},
        {"rank": 1, "name": "greedy-ratio", "family": "constructive", "uses_mip": False,
         "plan": "add items by decreasing value/weight while they fit", **METHOD_ANSWERS},
    ],
    "cut_families": ["cover inequalities: sum_{i in C} x_i <= |C| - 1 for C with total weight > W"],
    "variant_differences": [],
    "literature": [{"title": "Knapsack Problems", "year": 2004, "url": "", "relevance": "standard reference"}],
}


def formulation_json(**changes) -> dict:
    data = copy.deepcopy(FORMULATION)
    data.update(changes)
    return data


def a2_reply(code: str, mapping: dict | None = None) -> str:
    mapping = mapping if mapping is not None else {"R1": "solve: load check", "R2": "chosen built once",
                                                   "R3": "objective", "R4": "return dict"}
    return ("Here is the solver.\n\n" + fenced(code) + "\n\n"
            + as_json({"mapping": mapping, "notes": "reads instance['items']; ids kept as given"}))


GREEDY = '''import time
_START = time.monotonic()


# EVOLVE-BLOCK-START
def _order(items):
    return sorted(items, key=lambda it: (-it["value"] / max(it["weight"], 1), it["id"]))
# EVOLVE-BLOCK-END


def solve(instance, time_limit_s):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    capacity = instance["capacity"]
    chosen, load = [], 0
    for item in _order(instance["items"]):
        if load + item["weight"] <= capacity:
            chosen.append(item["id"])
            load += item["weight"]
    picked = set(chosen)
    value = sum(it["value"] for it in instance["items"] if it["id"] in picked)
    return {"objective_value": value, "chosen": chosen}
'''

GREEDY_V2 = GREEDY.replace("max(it[\"weight\"], 1)", "max(it[\"weight\"], 1e-9)")

CRASH = '''def solve(instance, time_limit_s):
    raise RuntimeError("index bug in the decoder")
'''

MIP_SOLVER = '''import time
_START = time.monotonic()

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

VARIABLES = "x[i]: 1 if the item with id i is chosen"


def _name(item_id):
    return f"x[{item_id}]"


def export_model(instance):
    items = instance["items"]
    return {
        "sense": "maximize",
        "objective": {_name(it["id"]): float(it["value"]) for it in items},
        "constant": 0.0,
        "variables": {_name(it["id"]): [0, 1, "I"] for it in items},
        "constraints": [[{_name(it["id"]): float(it["weight"]) for it in items}, None, float(instance["capacity"])]],
    }


def to_variables(instance, solution):
    chosen = set(solution.get("chosen", []))
    return {_name(it["id"]): 1.0 if it["id"] in chosen else 0.0 for it in instance["items"]}


def _solve(model, rows, integral, seconds):
    names = list(model["variables"])
    index = {n: k for k, n in enumerate(names)}
    c = np.array([-model["objective"].get(n, 0.0) for n in names])
    matrix = np.zeros((len(rows), len(names)))
    low, high = [], []
    for r, (coefs, lo, hi) in enumerate(rows):
        for n, v in coefs.items():
            matrix[r, index[n]] = v
        low.append(-np.inf if lo is None else lo)
        high.append(np.inf if hi is None else hi)
    result = milp(c, constraints=LinearConstraint(matrix, low, high),
                  integrality=np.full(len(names), 1 if integral else 0), bounds=Bounds(0, 1),
                  options={"time_limit": max(0.5, seconds)})
    return names, result.x


def solve(instance, time_limit_s):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    capacity = instance["capacity"]
    weight = {it["id"]: it["weight"] for it in instance["items"]}
    value = {it["id"]: it["value"] for it in instance["items"]}
    best, load = [], 0
    for it in sorted(instance["items"], key=lambda it: -it["value"] / max(it["weight"], 1)):
        if load + it["weight"] <= capacity:
            best.append(it["id"])
            load += it["weight"]
    try:
        model = export_model(instance)
        rows = list(model["constraints"])
        # EVOLVE-BLOCK-START
        rounds = 3
        # EVOLVE-BLOCK-END
        for r in range(rounds):
            names, x = _solve(model, rows, False, deadline - time.monotonic())
            if x is None:
                break
            try:
                cuts = separate(instance, dict(zip(names, x.tolist())), r)
            except Exception:
                cuts = []
            added = 0
            for cut in cuts or []:
                try:
                    coefs, sense, rhs, _family = cut
                    if all(n in model["variables"] for n in coefs):
                        rows.append([dict(coefs), None if sense == "<=" else rhs, None if sense == ">=" else rhs])
                        added += 1
                except Exception:
                    continue
            if not added:
                break
        names, x = _solve(model, rows, True, deadline - time.monotonic())
        if x is not None:
            chosen = [int(n[2:-1]) for n, v in zip(names, x) if v > 0.5]
            if sum(weight[i] for i in chosen) <= capacity and sum(value[i] for i in chosen) > sum(value[i] for i in best):
                best = chosen
    except Exception:
        pass
    return {"objective_value": sum(value[i] for i in best), "chosen": best}
'''

COVER_MODULE = '''def separate(instance, point, round_index):
    # EVOLVE-BLOCK-START
    capacity = instance["capacity"]
    items = sorted(instance["items"], key=lambda it: -point.get(f"x[{it['id']}]", 0.0))
    cover, load = [], 0
    for item in items:
        cover.append(item["id"])
        load += item["weight"]
        if load > capacity:
            return [({f"x[{i}]": 1.0 for i in cover}, "<=", float(len(cover) - 1), "cover")]
    return []
    # EVOLVE-BLOCK-END
'''

BAD_NAMES_MODULE = COVER_MODULE.replace('f"x[{i}]"', 'f"y_{i}"')
