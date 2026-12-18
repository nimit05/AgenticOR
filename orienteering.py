"""Independent checks and fresh development cases for the Orienteering task."""

import json
from heapq import heappop, heappush
from itertools import combinations, pairwise
from math import ceil, dist
from random import Random

from frontieror.data import Instance

from policy import Rejected


def task(problem, *, extended=False):
    """Keep the entire route and serialization contract in a compact prompt."""
    scope = (
        "Use concise helpers as needed. Use only the Python standard library."
        if extended
        else "Use one function, no more than 80 lines."
    )
    return f"""Write a single concise Python 3.14 function solve(instance, time_limit_s)
for Orienteering. Maximize total prize of a simple cycle within travel budget t0.
Output only Python. No CLI, eval, file or network access, hardcoded cases, classes,
type hints, or external libraries. {scope}

JSON input schema:
{problem.instance_schema}
City ids are 1 through n inclusive. Convert prizes to a dict with int keys.
Make an (n+1) by (n+1) zero matrix with independent rows. For every travel_times
key like "(1,2)" strip parentheses, split on comma, convert to int, set BOTH directions.
All distances and prizes are nonnegative integers, possibly zero. Depot prize is 0.

First initialize best prize to -1 and scan every pair of distinct non-depot cities
to save the best affordable closed triangle. This is a fallback ONLY. Next optimize
variable length tours, potentially hundreds of stops. Replace the best tour only
with a higher prize feasible tour visiting at least two distinct non-depot cities.
No city repeats except the depot closing the tour. Always include return travel.
Scale to large n. Use a set for membership and constant-time travel updates.
No exhaustive permutations, per-city restarts or repeated summing of entire routes
in inner loops. Check time.monotonic() periodically and finish well before
time_limit_s seconds. End when the planned search finishes, even if time remains.

Single return at the end with exactly these four dict fields:
tour = best closed list of city IDs, starts AND ends with depot
visited_nodes = tour[:-1] including the depot ONCE
edges = list of two-element lists from consecutive pairs in tour, including return
objective_value = sum of prizes of visited_nodes recomputed from this tour
"""


def design(index, improving=False, *, extended=False):
    """Distinct search directions for model calls. No solver code is supplied."""
    if extended:
        goals = (
            (
                (
                    "Improve the parent's weakest move. Use profitable exchanges, "
                    "2-opt, or limited destroy and repair to break local optima. "
                    "Keep the original solution if the improvement attempt fails."
                ),
                (
                    "Explore alternative starts and random perturbations with a fixed "
                    "random seed. Exploit free insertions after travel reductions."
                ),
                (
                    "Improve the prize collected per unit travel. Use fast candidate "
                    "lists, remove low-value stops, then refill and polish the route."
                ),
            )
            if improving
            else (
                (
                    "Write a compact iterated local search under 140 lines. Use "
                    "prize per step greedy construction with return reserved. "
                    "Improve using insertions, 2-opt, and perturbations. Keep "
                    "the highest prize feasible route. Prioritize fast code."
                ),
                (
                    "Design an independent approach exploiting short edges. Consider "
                    "a sparse candidate graph, guided search on prize minus penalized "
                    "travel, or a randomized restricted candidate list with local moves."
                ),
            )
        )
        return (
            goals[index % len(goals)]
            + """
Quality is crucial. Expect both geometric and dense integer shortest path metrics
with many ties, including hundreds of cities and small edge costs. A viable route
can visit a substantial fraction of the cities. Spend nearly all of the travel
budget when profitable. Use incremental costs, efficient data structures and
bounded work. Check a monotonic deadline inside expensive loops. Allow at least
25% CPU time headroom for loading and output. Scale work down on small cases.
Preserve feasibility throughout. Provide the entire program without commentary.
"""
        )
    if improving:
        return (
            (
                "After construction, try every unvisited city once in descending "
                "prize order. Insert at its cheapest feasible position in the "
                "best tour including the return edge. Use the extra travel cost "
                "(two new links minus replaced link), including zero. O(n squared)."
            ),
            (
                "Try up to four passes of 2-opt reversals that strictly reduce cost, "
                "comparing only the two changed edges. Keep depot endpoints fixed. "
                "Insert new stops with any savings. Retain the original if better."
            ),
            (
                "Diversify by trying up to six different first stops with high "
                "prize per travel from depot. Include the original greedy strategy. "
                "Keep the highest prize feasible result across trials."
            ),
        )[index % 3]
    seeds = (
        (
            "One forward greedy walk, O(n squared) total. Start only at the depot "
            "with travel spent zero, and a set of unvisited cities. At each step "
            "scan that set once. Choose the highest prize divided by max(1, step "
            "cost) from the current last city, among those whose step cost PLUS "
            "their distance back to depot fits the remaining budget. Append it, "
            "remove it from the set and charge only the step cost. Stop when no "
            "city fits, then close the route and compare against the triangle. "
            "No other starts, powers or insertions. Keep it under 55 lines."
        ),
        (
            "Use four forward greedy walks in total. "
            "Exactly one route per power. Start each with just the depot. At each "
            "step choose the highest prize / (max(1, travel from last stop) ** power). "
            "Try powers 1, 1.5, 2 and 3. Consider only cities for which travel "
            "so far plus this step plus travel from the candidate to depot fits t0. "
            "Reserve the return cost without charging it twice. Stop when no addition "
            "fits. Compare all completed valid constructions against the fallback."
        ),
        (
            "Build an independent greedy route from the depot, extending at the end "
            "with the highest prize per unit travel among feasible unvisited cities. "
            "Reserve travel back from each candidate to depot. Then in descending "
            "prize order try each remaining city for cheapest extra travel insertion "
            "in any edge, including the return. Use two added costs minus the "
            "removed cost. Include free insertions. Compare against the fallback."
        ),
    )
    return seeds[index % len(seeds)]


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
    return {
        "stops": len(nodes) - 1,
        "cities": data["n"],
        "travel": travel,
        "budget": data["t0"],
        "available_prize": sum(data["prizes"].values()),
    }


def check_growth(data, solution, stats):
    """Training signal only. Detect two-stop routes with an obvious missed prize."""
    if stats["stops"] != 2:
        return
    tour = solution["tour"]
    times = data["travel_times"]

    def cost(a, b):
        return times[f"({min(a, b)},{max(a, b)})"]

    for city in range(1, data["n"] + 1):
        if city in tour or not data["prizes"][str(city)]:
            continue
        for a, b in pairwise(tour):
            extra = cost(a, city) + cost(city, b) - cost(a, b)
            if stats["travel"] + extra <= data["t0"]:
                raise Rejected(
                    "Stopped after two non-depot cities despite a feasible profitable "
                    "insertion. Keep growing the route beyond the fallback triangle."
                )


def graph_metric(rng, n):
    """Shortest paths on a fresh random graph, like the public data generator."""
    nodes = range(1, n + 1)
    graph = [[] for _ in range(n + 1)]
    for i, j in combinations(nodes, 2):
        cost = rng.randint(1, 100)
        graph[i].append((cost, j))
        graph[j].append((cost, i))
    for row in graph:
        row.sort()
    times = {}
    # Direct edges cost at most 100. After solving from the depot, twice
    # its farthest distance also bounds every shortest path via the depot.
    cutoff = 100
    for source in nodes:
        distances = [101] * (n + 1)
        distances[source] = 0
        queue = [(0, source)]
        while queue:
            length, u = heappop(queue)
            if length != distances[u]:
                continue
            for cost, v in graph[u]:
                candidate = length + cost
                if candidate > cutoff:
                    break
                if candidate < distances[v]:
                    distances[v] = candidate
                    heappush(queue, (candidate, v))
        if source == 1:
            cutoff = min(cutoff, 2 * max(distances[1:]))
        for target in range(source + 1, n + 1):
            times[f"({source},{target})"] = distances[target]
    return times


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
            nodes = range(1, n + 1)
            if n >= 100:
                times = graph_metric(rng, n)
                budget = rng.randint(n // 3, 2 * n // 3)
            else:
                coords = {i: (rng.randrange(100), rng.randrange(100)) for i in nodes}
                times = {
                    f"({i},{j})": ceil(dist(coords[i], coords[j]))
                    for i, j in combinations(nodes, 2)
                }
                budget = rng.randint(65, 140)
            triangle = min(
                times[f"(1,{i})"] + times[f"(1,{j})"] + times[f"({i},{j})"]
                for i, j in combinations(range(2, n + 1), 2)
            )
            data = {
                "n": n,
                "depot": 1,
                "prizes": {str(i): rng.randint(1, 100) if i != 1 else 0 for i in nodes},
                "travel_times": times,
                "t0": max(triangle, budget),
            }
            path = folder / f"{split}-{n}.json"
            path.write_text(json.dumps(data))
            result[split].append(Instance(path.stem, path, limit))
    return result
