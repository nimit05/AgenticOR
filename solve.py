"""Fixed Orienteering pilot for offline experiments only."""
import argparse
import json
import time
from itertools import combinations
from pathlib import Path

POWER = 1.0
BIAS = 1.0


def solve(data, seconds, power=POWER, bias=BIAS):
    deadline = time.monotonic() + 0.9 * seconds
    depot = data["depot"]
    p = {int(k): v for k, v in data["prizes"].items()}
    d = {}
    for key, cost in data["travel_times"].items():
        a, b = map(int, key.strip("()").split(","))
        d[a, b] = d[b, a] = cost

    remaining = set(p) - {depot}
    def rank(value, cost):
        return value / (bias + max(cost, 0)) ** power

    def triangles():
        for a, b in combinations(sorted(remaining), 2):
            length = d[depot, a] + d[a, b] + d[b, depot]
            if length <= data["t0"]:
                yield rank(p[a]+p[b], length), -length, a, b

    _, neg_length, a, b = max(triangles())
    remaining.difference_update((a, b))
    tour = [depot, a, b, depot]
    slack = data["t0"] + neg_length
    while remaining and time.monotonic() < deadline:
        best = None
        for city in remaining:
            delta, pos = min((d[u, city]+d[city, v]-d[u, v], i)
                             for i, (u, v) in enumerate(zip(tour, tour[1:]), 1))
            move = rank(p[city], delta), -delta, city, pos
            if delta <= slack and (best is None or move > best):
                best = move
            if time.monotonic() >= deadline:
                break
        if best is None:
            break
        _, gain, city, pos = best
        slack += gain
        tour.insert(pos, city)
        remaining.remove(city)
    return dict(tour=tour, visited_nodes=tour[:-1],
                edges=[sorted(edge) for edge in zip(tour, tour[1:])],
                objective_value=sum(p[c] for c in tour[:-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit", type=int, required=True)
    args = parser.parse_args()
    result = solve(json.loads(args.instance.read_text()), args.time_limit)
    args.output.write_text(json.dumps(result))
