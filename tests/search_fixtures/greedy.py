"""Toy knapsack greedy solver body (test fixture for A3): the ordering rule is the evolvable part."""


def _order(items):
    # EVOLVE-BLOCK-START
    key = lambda it: it["weight"]
    return sorted(items, key=key)
    # EVOLVE-BLOCK-END


def solve(instance, time_limit_s):
    chosen, weight = [], 0
    for it in _order(list(instance["items"])):
        if weight + it["weight"] <= instance["capacity"]:
            chosen.append(it["id"])
            weight += it["weight"]
    values = {it["id"]: it["value"] for it in instance["items"]}
    return {"objective_value": float(sum(values[i] for i in chosen)), "chosen": chosen}
