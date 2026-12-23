"""Feasibility checker for the toy pickup-and-delivery fixtures toypdp (minimize distance) and toypdpmax (maximize
profit): the same CLI and result format as the published checkers. Test asset of plan task 11 (fora.alns).

Instance: {"objective": "min_distance" | "max_profit", "vehicles": int, "depot": [x, y], "capacity": optional number,
"max_length": optional number, "cost_per_unit": number (max_profit), "requests": [{"id": int >= 1, "pickup": [x, y],
"delivery": [x, y], "load": number, "prize": number, "mandatory": bool}]}. Under min_distance every request is
mandatory. Solution: {"routes": [[stop, ...], ...] at most one per vehicle, stop = +id (pickup) or -id (delivery),
"objective_value": number}. Hard rules: known ids, each stop at most once, a served request's pickup and delivery on
the same route with the pickup first (linked decisions), every mandatory request served, the load on board never above
"capacity" and each route's length (depot, stops, depot; Euclidean) at most "max_length" when those are present.
Objective: min_distance, the total length; max_profit, the served prizes minus cost_per_unit times the total length.
"""
import argparse
import json
import math


def main():
    parser = argparse.ArgumentParser()
    for name in ("--instance_path", "--solution_path", "--result_path"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    with open(args.instance_path) as handle:
        instance = json.load(handle)
    with open(args.solution_path) as handle:
        solution = json.load(handle)
    requests = {int(r["id"]): r for r in instance.get("requests") or []}
    maximize = instance.get("objective") == "max_profit"
    depot = instance.get("depot") or [0, 0]
    capacity, limit = instance.get("capacity"), instance.get("max_length")
    violations = []
    routes = solution.get("routes")
    if not isinstance(routes, list) or not all(isinstance(r, list) for r in routes):
        violations.append("routes must be a list of lists")
        routes = []
    if len(routes) > int(instance.get("vehicles", 1)):
        violations.append(f"{len(routes)} routes for {instance.get('vehicles')} vehicles")
    seen, served, total = set(), set(), 0.0
    for k, route in enumerate(routes):
        if not all(isinstance(s, int) and not isinstance(s, bool) for s in route):
            violations.append(f"route {k}: stops must be integers")
            continue
        here, length, load, picked = depot, 0.0, 0.0, set()
        for stop in route:
            rid = abs(stop)
            if rid not in requests:
                violations.append(f"route {k}: unknown request {rid}")
                continue
            if stop in seen:
                violations.append(f"route {k}: stop {stop} visited twice")
            seen.add(stop)
            if stop > 0:
                picked.add(rid)
                load += float(requests[rid].get("load", 0))
                point = requests[rid]["pickup"]
            else:
                if rid not in picked:
                    violations.append(f"route {k}: delivery of request {rid} without its pickup before it")
                else:
                    served.add(rid)
                load -= float(requests[rid].get("load", 0))
                point = requests[rid]["delivery"]
            if capacity is not None and load > float(capacity) + 1e-9:
                violations.append(f"route {k}: load {load:g} above capacity {capacity}")
            length += math.hypot(point[0] - here[0], point[1] - here[1])
            here = point
        length += math.hypot(depot[0] - here[0], depot[1] - here[1])
        orphans = sorted(picked - served)
        if orphans:
            violations.append(f"route {k}: requests {orphans[:5]} picked up but not delivered on the same route")
        if limit is not None and length > float(limit) + 1e-6:
            violations.append(f"route {k}: length {length:.6f} above max_length {limit}")
        total += length
    for rid, r in requests.items():
        if (not maximize or r.get("mandatory")) and rid not in served:
            violations.append(f"mandatory request {rid} is not served")
    if maximize:
        value = sum(float(requests[r].get("prize", 0)) for r in served) - float(instance.get("cost_per_unit", 1.0)) * total
    else:
        value = total
    reported = solution.get("objective_value")
    if not isinstance(reported, (int, float)) or abs(reported - value) > 1e-6 * max(1.0, abs(value)):
        violations.append(f"objective_value {reported} differs from recomputed {value}")
    with open(args.result_path, "w") as handle:
        json.dump({"feasible": not violations, "violations": violations[:20], "computed_objective_value": value}, handle)


if __name__ == "__main__":
    main()
