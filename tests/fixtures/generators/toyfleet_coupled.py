"""Test fixture (plan task 3): the failure mode of the saved Wang training generator on the toy shuttle problem. One
size knob drives every dimension together (records 2m, destinations 2m, routes 4m) and the demand matrix is dense,
so the instance and the planted witness grow with m**2: a byte ratio read as a size multiplier overshoots."""
import random

SIZE_MAX = 25.0


def generate(seed, knobs):
    rng = random.Random(seed)
    m = float(knobs["size"])
    rows, cols, count = max(2, round(2 * m)), max(2, round(2 * m)), max(3, round(4 * m))
    demand = [{"time": t, "counts": [rng.randint(1, 3) for _ in range(cols)]} for t in range(rows)]
    routes = [{"stops": [j], "cost": rng.randint(3, 9)} for j in range(cols)]
    while len(routes) < count:
        stops = sorted(rng.sample(range(cols), min(cols, rng.randint(1, 3))))
        routes.append({"stops": stops, "cost": rng.randint(5, 15)})
    trips = [{"route": j, "board": [record["counts"][j]]} for record in demand for j in range(cols)]
    cost = sum(routes[t["route"]]["cost"] for t in trips)
    return {"instance": {"capacity": 3, "demand": demand, "routes": routes},
            "witness": {"objective_value": float(cost), "trips": trips},
            "measures": {"records": rows, "destinations": cols, "routes": count}}
