"""Test fixture (plan task 3): a last-mile shuttle instance generator in the public instance format that honours
knobs["dimensions"] for the arrival records, the destinations and the routes independently, so a high-route,
low-arrival shape (the registry's high-route failures) can be drawn with a small, submittable planted witness.

Construction: one single-stop route per destination (plus multi-stop routes up to the requested count); every
demanded destination releases a few passengers in one arrival record; the witness sends one trip per
(record, destination) on that destination's single-stop route, on the first shuttle free at or after the release.
The objective is recomputed exactly as the published checker does (waiting = passengers x (departure - release))."""
import random

SIZE_MAX = 25.0
DIMENSIONS = {"arrivals[]": "train arrival records", "arrivals[].counts[]": "destinations",
              "routes[]": "preselected routes"}


def generate(seed, knobs):
    rng = random.Random(seed)
    m = float(knobs["size"])
    dims = knobs.get("dimensions") or {}
    records = max(1, int(dims.get("arrivals[]", max(2, round(2 * m)))))
    stops = max(1, int(dims.get("arrivals[].counts[]", max(2, round(2 * m)))))
    count = max(stops, int(dims.get("routes[]", max(4, round(4 * m)))))
    fleet, capacity = max(1, min(66, stops // 4 or 1)), 12
    wait_weight, ride_weight = rng.choice(((2, 1), (3, 2), (1, 1)))
    times = sorted(rng.sample(range(0, 4 * records + 1), records))
    arrivals = [{"time": t, "counts": [0] * stops} for t in times]
    for j in range(stops):
        arrivals[rng.randrange(records)]["counts"][j] = rng.randint(1, capacity)
    routes = []
    for j in range(stops):
        ride = rng.randint(2, 9)
        routes.append({"stops": [j], "ride_times": [ride], "duration": 2 * ride + rng.randint(0, 3)})
    while len(routes) < count:
        visit = sorted(rng.sample(range(stops), min(stops, rng.randint(2, 6))))
        rides, clock = [], 0
        for _ in visit:
            clock += rng.randint(1, 6)
            rides.append(clock)
        routes.append({"stops": visit, "ride_times": rides, "duration": clock + rng.randint(2, 10)})
    order = list(range(len(routes)))
    rng.shuffle(order)
    position = {old: new for new, old in enumerate(order)}
    shuffled = [routes[old] for old in order]
    free = [0] * fleet
    trips, waiting, riding = [], 0, 0
    for record in arrivals:
        for j, q in enumerate(record["counts"]):
            if not q:
                continue
            vehicle = min(range(fleet), key=lambda v: (max(free[v], record["time"]), v))
            departure = max(free[vehicle], record["time"])
            route = routes[j]
            free[vehicle] = departure + route["duration"]
            trips.append({"vehicle": vehicle, "departure": departure, "route": position[j], "board": [q]})
            waiting += q * (departure - record["time"])
            riding += q * route["ride_times"][0]
    last = max([t["departure"] for t in trips] + [times[-1]]) + rng.randint(0, 5)
    instance = {"fleet_size": fleet, "capacity": capacity, "wait_weight": wait_weight, "ride_weight": ride_weight,
                "last_departure": last, "arrivals": arrivals, "routes": shuffled}
    objective = wait_weight * waiting + ride_weight * riding
    return {"instance": instance, "witness": {"objective_value": objective, "trips": trips},
            "measures": {"records": records, "destinations": stops, "routes": count, "trips": len(trips)}}
