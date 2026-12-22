"""Test fixture (plan task 3): the toy shuttle generator revised to honour knobs["dimensions"]: records, destinations
and routes are set independently (a high-route, low-record shape), and the witness stays proportional to the
demand actually drawn."""
import random

SIZE_MAX = 25.0
DIMENSIONS = {"demand[]": "demand records", "demand[].counts[]": "destinations", "routes[]": "routes"}


def generate(seed, knobs):
    rng = random.Random(seed)
    m = float(knobs["size"])
    dims = knobs.get("dimensions") or {}
    rows = int(dims.get("demand[]", max(2, round(2 * m))))
    cols = int(dims.get("demand[].counts[]", max(2, round(2 * m))))
    count = max(cols, int(dims.get("routes[]", max(3, round(4 * m)))))
    demand = [{"time": t, "counts": [0] * cols} for t in range(rows)]
    for j in range(cols):  # every destination is demanded once: the witness grows with the destinations only
        demand[rng.randrange(rows)]["counts"][j] = rng.randint(1, 3)
    routes = [{"stops": [j], "cost": rng.randint(3, 9)} for j in range(cols)]
    while len(routes) < count:
        stops = sorted(rng.sample(range(cols), min(cols, rng.randint(1, 3))))
        routes.append({"stops": stops, "cost": rng.randint(5, 15)})
    trips = [{"route": j, "board": [record["counts"][j]]} for record in demand for j in range(cols) if record["counts"][j]]
    cost = sum(routes[t["route"]]["cost"] for t in trips)
    return {"instance": {"capacity": 3, "demand": demand, "routes": routes},
            "witness": {"objective_value": float(cost), "trips": trips},
            "measures": {"records": rows, "destinations": cols, "routes": count}}
