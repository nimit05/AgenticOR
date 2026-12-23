"""Feasibility checker for the toy unsplittable multicommodity flow fixture (same CLI and result format as the
published checkers): every commodity exactly once, either rejected with no arcs or routed on one directed path of
existing arcs from its origin to its destination with no arc repeated; arc capacities; objective = sum over rejected
commodities of artificial_arc_cost * demand plus, for routed ones, the arc costs times the demand."""
import argparse
import json


def check(instance, solution):
    arcs = {a["arc_id"]: a for a in instance["network"]["arcs"]}
    commodities = {c["commodity_id"]: c for c in instance["commodities"]["commodity_list"]}
    violations, load, cost = [], {a: 0 for a in arcs}, 0
    rows = solution.get("commodities") if isinstance(solution, dict) else None
    if not isinstance(rows, list):
        return ["commodities must be a list"], None
    seen = set()
    for row in rows:
        k = row.get("commodity_id") if isinstance(row, dict) else None
        if k not in commodities:
            violations.append(f"unknown commodity {k!r}")
            continue
        if k in seen:
            violations.append(f"commodity {k} appears twice")
            continue
        seen.add(k)
        c = commodities[k]
        path = row.get("path_arcs") or []
        if row.get("rejected") is True:
            if path:
                violations.append(f"commodity {k} is rejected but has path arcs")
            cost += c["artificial_arc_cost"] * c["demand"]
            continue
        if row.get("rejected") is not False or not path:
            violations.append(f"commodity {k} is neither rejected nor routed")
            continue
        node, used = c["origin"], set()
        for entry in path:
            aid = entry.get("arc_id") if isinstance(entry, dict) else None
            arc = arcs.get(aid)
            if arc is None:
                violations.append(f"commodity {k}: unknown arc {aid!r}")
                break
            if (entry.get("from"), entry.get("to")) != (arc["from_node"], arc["to_node"]):
                violations.append(f"commodity {k}: arc {aid} endpoints do not match")
                break
            if arc["from_node"] != node:
                violations.append(f"commodity {k}: the path breaks at arc {aid}")
                break
            if aid in used:
                violations.append(f"commodity {k}: arc {aid} used twice")
                break
            used.add(aid)
            node = arc["to_node"]
            load[aid] += c["demand"]
            cost += arc["cost"] * c["demand"]
        else:
            if node != c["destination"]:
                violations.append(f"commodity {k}: the path ends at {node}, not {c['destination']}")
    missing = sorted(set(commodities) - seen)
    if missing:
        violations.append(f"commodities {missing[:10]} are missing")
    for aid, value in load.items():
        if value > arcs[aid]["capacity"]:
            violations.append(f"arc {aid}: load {value} exceeds capacity {arcs[aid]['capacity']}")
    return violations, cost


def main():
    parser = argparse.ArgumentParser()
    for name in ("--instance_path", "--solution_path", "--result_path"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    with open(args.instance_path) as handle:
        instance = json.load(handle)
    with open(args.solution_path) as handle:
        solution = json.load(handle)
    violations, value = check(instance, solution)
    reported = solution.get("objective_value") if isinstance(solution, dict) else None
    if value is not None and (not isinstance(reported, (int, float)) or isinstance(reported, bool)
                              or abs(reported - value) > 1e-6 * max(1, abs(value))):
        violations.append(f"objective_value {reported} differs from the recomputed {value}")
    with open(args.result_path, "w") as handle:
        json.dump({"feasible": not violations, "violations": violations, "computed_objective_value": value}, handle)


if __name__ == "__main__":
    main()
