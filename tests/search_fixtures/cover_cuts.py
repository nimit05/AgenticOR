"""Cover inequalities for the knapsack row (test fixture): a set C with total weight above the capacity
cannot be chosen completely, so sum_{i in C} x_i <= |C| - 1 holds for every feasible 0/1 solution."""


def _rows(instance):
    return [({f"x[{it['id']}]": float(it["weight"]) for it in instance["items"]}, float(instance["capacity"]))]


def separate(instance, point, round_index):
    # EVOLVE-BLOCK-START
    max_cuts = 5
    min_violation = 1e-6
    # EVOLVE-BLOCK-END
    cuts = []
    for weights, capacity in _rows(instance):
        # EVOLVE-BLOCK-START
        order = sorted((v for v in weights if weights[v] > 0),
                       key=lambda v: ((1.0 - point.get(v, 0.0)) / weights[v], v))
        cover, total = [], 0.0
        for v in order:
            cover.append(v)
            total += weights[v]
            if total > capacity:
                break
        if total > capacity and sum(point.get(v, 0.0) for v in cover) > len(cover) - 1 + min_violation:
            cuts.append(({v: 1.0 for v in cover}, "<=", float(len(cover) - 1), "cover"))
        # EVOLVE-BLOCK-END
    return cuts[:max_cuts]
