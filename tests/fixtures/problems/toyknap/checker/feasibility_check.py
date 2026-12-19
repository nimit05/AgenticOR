"""Feasibility checker for the toy knapsack fixture (same CLI and result format as the published checkers)."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    for name in ("--instance_path", "--solution_path", "--result_path"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()
    instance = json.load(open(args.instance_path))
    solution = json.load(open(args.solution_path))
    items = {it["id"]: it for it in instance["items"]}
    violations = []
    chosen = solution.get("chosen")
    if not isinstance(chosen, list):
        violations.append("chosen must be a list")
        chosen = []
    if len(set(chosen)) != len(chosen):
        violations.append("an item is chosen twice")
    unknown = [c for c in chosen if c not in items]
    if unknown:
        violations.append(f"unknown items {unknown[:5]}")
    weight = sum(items[c]["weight"] for c in chosen if c in items)
    if weight > instance["capacity"]:
        violations.append(f"weight {weight} exceeds capacity {instance['capacity']}")
    value = sum(items[c]["value"] for c in set(chosen) if c in items)
    reported = solution.get("objective_value")
    if not isinstance(reported, (int, float)) or abs(reported - value) > 1e-6 * max(1, abs(value)):
        violations.append(f"objective_value {reported} differs from recomputed {value}")
    result = {"feasible": not violations, "violations": violations, "computed_objective_value": value}
    json.dump(result, open(args.result_path, "w"))


if __name__ == "__main__":
    main()
