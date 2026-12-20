"""Vehicle Routing tests for pickups and deliveries at the same location."""

import json
from random import Random

from frontieror.data import Instance

from policy import Rejected


def paired_demand_cases(folder, problem):
    """Keep public geometry and make reverse visits possible under the load limit."""
    data = max(
        (json.loads(case.path.read_bytes()) for case in problem.instances),
        key=lambda row: row["num_customers"],
    )
    capacity = data["vehicle_capacity"]
    customers = sorted(data["customers"], key=lambda c: c["id"])
    distances = data["distance_matrix"]
    if capacity < 2 or [c["id"] for c in customers] != list(
        range(1, data["num_customers"] + 1)
    ):
        raise Rejected("Unexpected Vehicle Routing input")
    cases = []
    for seed, count in enumerate((40, 75, 100, 150, 199, 24)):
        count = min(count, len(customers))
        rng = Random(seed)
        low, high = max(1, capacity // 10), capacity // 2
        sample = {
            **data,
            "description": "Paired delivery and pickup regression",
            "num_customers": count,
            "seed_used": seed,
            "customers": [
                {
                    **c,
                    "delivery_demand": rng.randint(low, high),
                    "pickup_demand": rng.randint(low, high),
                }
                for c in customers[:count]
            ],
            "distance_matrix": [r[: count + 1] for r in distances[: count + 1]],
        }
        path = folder / f"paired-visit-{count}-{seed}.json"
        path.write_text(json.dumps(sample, separators=(",", ":")))
        cases.append(Instance(path.stem, path, 10))
    return cases
