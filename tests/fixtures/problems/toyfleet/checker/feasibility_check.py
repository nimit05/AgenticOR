"""Feasibility checker for the toy shuttle fixture (same CLI and result format as the published checkers)."""
import argparse
import json


def check(instance, solution):
    violations = []
    routes, capacity = instance["routes"], instance["capacity"]
    width = len(instance["demand"][0]["counts"]) if instance["demand"] else 0
    owed = [sum(record["counts"][j] for record in instance["demand"]) for j in range(width)]
    served = [0] * width
    cost = 0
    trips = solution.get("trips") if isinstance(solution, dict) else None
    if not isinstance(trips, list):
        return {"feasible": False, "violations": ["trips must be a list"], "computed_objective_value": None}
    for index, trip in enumerate(trips):
        route = trip.get("route") if isinstance(trip, dict) else None
        if type(route) is not int or not 0 <= route < len(routes):
            violations.append(f"trips[{index}].route is not a route index")
            continue
        board = trip.get("board")
        stops = routes[route]["stops"]
        if not isinstance(board, list) or len(board) != len(stops) or any(type(q) is not int or q < 0 for q in board):
            violations.append(f"trips[{index}].board needs one nonnegative integer per stop")
            continue
        if not 1 <= sum(board) <= capacity:
            violations.append(f"trips[{index}] boards {sum(board)} passengers (1 to {capacity})")
        for stop, q in zip(stops, board):
            served[stop] += q
        cost += routes[route]["cost"]
    for j, (need, got) in enumerate(zip(owed, served)):
        if need != got:
            violations.append(f"destination {j}: {got} served of {need}")
            break
    reported = solution.get("objective_value")
    if not isinstance(reported, (int, float)) or reported != cost:
        violations.append(f"objective_value {reported} differs from the recomputed {cost}")
    return {"feasible": not violations, "violations": violations[:20], "computed_objective_value": cost}


def main():
    parser = argparse.ArgumentParser()
    for name in ("--instance_path", "--solution_path", "--result_path"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    instance = json.load(open(args.instance_path))
    solution = json.load(open(args.solution_path))
    json.dump(check(instance, solution), open(args.result_path, "w"))


if __name__ == "__main__":
    main()
