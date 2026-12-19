"""An invalid module (test fixture): sum of all x <= 1 removes feasible knapsack solutions."""


def separate(instance, point, round_index):
    # EVOLVE-BLOCK-START
    names = [f"x[{it['id']}]" for it in instance["items"]]
    if sum(point.get(v, 0.0) for v in names) > 1 + 1e-6:
        return [({v: 1.0 for v in names}, "<=", 1.0, "clique")]
    return []
    # EVOLVE-BLOCK-END
