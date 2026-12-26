"""Private, solver-blind checks of A5 validation draws. No submission, score or result is an input."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def _paths(data):
    """Sample up to 48 demands. Prove two feasible simple paths by finding a detour around a path arc."""
    graph = defaultdict(list)
    for a in data["network"]["arcs"]:
        graph[a["from_node"]].append((a["to_node"], a["capacity"], a["arc_id"]))
    requests = data["commodities"]["commodity_list"]
    sample = requests[::max(1, math.ceil(len(requests) / 48))]
    alternatives = 0
    for request in sample:
        start, end = request["origin"], request["destination"]

        def path(avoid=None):
            prev = {start: None}
            queue = [start]
            for u in queue:
                if u == end:
                    edges = []
                    while u != start:
                        u, edge = prev[u]
                        edges.append(edge)
                    return edges
                for v, cap, edge in graph[u]:
                    if edge != avoid and cap >= request["demand"] and v not in prev:
                        prev[v] = (u, edge)
                        queue.append(v)
            return []

        route = path()
        if any(path(edge) for edge in route[::max(1, math.ceil(len(route) / 6))]):
            alternatives += 1
    return len(requests), alternatives / max(1, len(sample))


def _rotations(data, witness):
    """Count legs with overlapping, differently priced duties. Check for a feasible cost-changing exchange."""
    cols = data["constraint_matrix_A"]["columns"]
    costs = data["cost_vector"]
    selected = set(witness["selected_rotations"])
    owners = {leg: j for j in selected for leg in cols[j]}
    base = data["base_constraints"] if data["has_base_constraints"] else None
    limits = []
    if base:
        for row, low, high in zip(base["D_matrix"]["rows"], base["lower_bounds_d1"], base["upper_bounds_d2"]):
            limits.append((row, low, high, sum(row[j] for j in selected)))
    options = defaultdict(dict)
    coupled = set()
    exchanges = 0
    for j, legs in enumerate(cols):
        if j in selected or not legs:
            continue
        old = frozenset(owners[i] for i in legs)
        if len(old) != 2:
            continue
        union = frozenset(i for k in old for i in cols[k])
        other = options[old].get(union.difference(legs))
        options[old][frozenset(legs)] = j
        if other is None or costs[j] + costs[other] == sum(costs[k] for k in old):
            continue
        if all(low <= total + row[j] + row[other] - sum(row[k] for k in old) <= high
               for row, low, high, total in limits):
            coupled.update(union)
            exchanges += 1
    return len(owners), len(coupled) / max(1, len(owners)), exchanges


def _measure(slug, data, witness):
    """Return a scale and a problem-specific opportunity for competing decisions."""
    if slug == "hoffman1993":
        n, fraction, count = _rotations(data, json.loads(Path(witness).read_text()))
        return n, fraction, {"feasible_exchanges": count}
    if slug == "barnhart2000":
        n, fraction = _paths(data)
        return n, fraction, {}
    if slug == "wang2019_lmts":
        options = Counter(stop for r in data["routes"] for stop in set(r["stops"]))
        counts = [sum(col) for col in zip(*(a["counts"] for a in data["arrivals"]))]
        total = sum(counts)
        competing = sum(v for i, v in enumerate(counts) if options[i] > 1)
        waves = len({a["time"] for a in data["arrivals"] if sum(a["counts"])})
        loads = total / (data["fleet_size"] * data["capacity"])
        return total, competing / max(1, total) if waves > 1 else 0, {"waves": waves, "fleet_loads": loads}
    if slug == "nagy2015":
        customers = data["customers"]
        cap = data["vehicle_capacity"]
        loads = [(c["delivery_demand"], c["pickup_demand"]) for c in customers]
        sample = loads[::max(1, math.ceil(len(loads) / 64))]
        pairs = [a + c <= cap and b + d <= cap for i, (a, b) in enumerate(sample) for c, d in sample[:i]]
        fraction = sum(pairs) / max(1, len(pairs))
        return len(customers), min(fraction, 1 - fraction), {"clustered": data["clustered"]}
    if slug == "bodur2017":
        fs = data["facilities"]
        return len(data["customers"]), int(len(fs) > 1 and len({f["opening_cost"] for f in fs}) > 1), {}
    if slug == "cordeau2006":
        windows = {(r["earliest_time"], r["latest_time"]) for r in data["nodes"]}
        return data["num_users"], int(data["num_vehicles"] > 1 and len(windows) > 1), {}
    if slug == "fischetti1998":
        return data["n"], int(0 < data["t0"] and len({v for v in data["prizes"].values() if v > 0}) > 1), {}
    if slug == "stocksim2026":
        items = data["items"]
        return len(items) * data["days"], int(len({tuple(v) for v in data["demand"]}) > 1 and
                                             any(i["regular"] != i["express"] for i in items)), {}
    return None, None, {}


def assess(slug, cases):
    """Judge the generator as a batch, before measurement. Never cherry-pick individual outcomes."""
    rows, problems, seen = [], [], set()
    for case in cases:
        expected = case.expected or {}
        if expected.get("feasible") is not True or expected.get("witness_objective") is None:
            problems.append("Provide a checker-accepted witness with an objective for every input.")
            continue
        try:
            path = Path(case.path)
            if path.stat().st_size > 64 * 1024 * 1024:
                # Avoid expanding very large matrices a second time in the coordinator.
                with path.open("rb") as stream:
                    key = hashlib.file_digest(stream, "sha256").hexdigest()
                scale, signal, extra = None, None, {"inspection": "byte identity only"}
            else:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    for field in ("seed", "seed_used", "instance_id", "generation_metadata", "generation_attempt"):
                        data.pop(field, None)
                key = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                scale, signal, extra = _measure(slug, data, expected.get("witness"))
            if key in seen:
                problems.append("Generate distinct inputs, varying more than a seed or identifier.")
            seen.add(key)
            rows.append({"scale": scale, "choice": signal, **extra})
        except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError) as error:
            problems.append(f"Cannot inspect generated structure ({type(error).__name__}).")
    signals = [r["choice"] for r in rows if r["choice"] is not None]
    scales = [r["scale"] for r in rows if r["scale"] is not None]
    if not rows:
        problems.append("No witnessed inputs to assess.")
    if len(scales) >= 3 and max(scales) == min(scales):
        problems.append("Vary the realized problem size across the requested scales.")
    minimum = {"barnhart2000": .10, "wang2019_lmts": .25, "nagy2015": .01}.get(slug, .000001)
    if signals and sum(s >= minimum for s in signals) * 2 < len(signals):
        problems.append({
            "barnhart2000": "Give at least 10% of demands two capacity-feasible paths with shared bottlenecks.",
            "hoffman1993": "Include overlapping pairs of duties with a feasible differently priced two-duty exchange.",
            "wang2019_lmts": "Use multiple active arrival waves and competing routes for at least 25% of passengers.",
            "nagy2015": "Vary loads so both compatible and incompatible customer pairs occur.",
        }.get(slug, "Provide competing choices with varied costs, demand or time windows."))
    return {"status": "reject" if problems else "pass" if signals else "basic",
            "inputs": rows, "problems": sorted(set(problems))}
