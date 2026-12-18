"""Independent checks and fresh development cases for the Orienteering task."""

import json
from itertools import combinations, pairwise
from math import ceil, dist
from random import Random

from frontieror.data import Instance

from policy import Rejected


def verify_tour(data, solution):
    tour = solution["tour"]
    depot = data["depot"]
    nodes = tour[:-1]
    if len(nodes) < 3 or tour[0] != depot or tour[-1] != depot:
        raise Rejected(
            "Tour must start and end at the depot and visit at least three cities"
        )
    if any(type(i) is not int or not 1 <= i <= data["n"] for i in tour):
        raise Rejected("Tour contains an invalid city identifier")
    if len(set(nodes)) != len(nodes):
        raise Rejected("Only the depot at the end may repeat in tour")
    if sorted(solution["visited_nodes"]) != sorted(nodes):
        raise Rejected(
            "visited_nodes must contain each city in tour exactly once. "
            "Do not repeat the closing depot in visited_nodes."
        )
    edges = [sorted(e) for e in pairwise(tour)]
    if sorted(edges) != sorted(sorted(e) for e in solution["edges"]):
        raise Rejected("Edges differ from tour")
    travel = sum(data["travel_times"][f"({a},{b})"] for a, b in edges)
    if (
        travel > data["t0"]
        or sum(data["prizes"][str(i)] for i in nodes) != solution["objective_value"]
    ):
        raise Rejected("Independent budget or prize check failed")


def suites(folder, seed, limit):
    """Generate all splits up front, with different sizes and budgets."""
    rng = Random(seed)
    result = {}
    for split, sizes in (
        ("train", (25, 150)),
        ("select", (32, 450)),
        ("blind", (60, 500)),
    ):
        result[split] = []
        for n in sizes:
            coords = {
                i: (rng.randrange(100), rng.randrange(100)) for i in range(1, n + 1)
            }
            times = {
                f"({i},{j})": ceil(dist(coords[i], coords[j]))
                for i, j in combinations(coords, 2)
            }
            triangle = min(
                times[f"(1,{i})"] + times[f"(1,{j})"] + times[f"({i},{j})"]
                for i, j in combinations(range(2, n + 1), 2)
            )
            data = {
                "n": n,
                "depot": 1,
                "prizes": {
                    str(i): rng.randint(1, 100) if i != 1 else 0 for i in coords
                },
                "travel_times": times,
                "t0": max(
                    triangle, rng.randint(65, 140) if n < 100 else rng.randint(190, 340)
                ),
            }
            path = folder / f"{split}-{n}.json"
            path.write_text(json.dumps(data))
            result[split].append(Instance(path.stem, path, limit))
    return result
