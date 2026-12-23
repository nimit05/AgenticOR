"""The declared relaxation of the toy unsplittable multicommodity flow problem (test fixture; the shape of the model
program an A4 decomposition proposal may attach for the tiny-case bound checks: fora.relaxation, CONTRACTS.md).

relaxation_model(instance) -> {"model": export_model-shaped node-arc model, "relaxed": [capacity row indices],
                               "requirements": {row index: "R2"}}
    variables x[k,a] (binary, only arcs whose capacity is at least commodity k's demand and that neither enter its
    origin nor leave its destination) and r[k] (binary: rejected); objective sum_k rejection_k r[k] + sum arc cost x d;
    retained rows (X): flow conservation of each commodity with rejection; relaxed rows: arc capacities (R2).
claimed_bound(instance, prices) -> the Lagrangian lower bound -sum_a price_a cap_a + sum_k min(rejection_k,
    d_k * shortest priced path), with an exact Dijkstra on the individually feasible arcs (prices keyed by row index).
pool_bound(instance, prices) -> the same with each commodity restricted to the first path it ever finds (a restricted
    pool): an overestimate of d, NOT a bound (the bound checker must refute it whenever the pool misses the minimizer).
Standard library only; no fora import.
"""

import heapq


def _parts(instance):
    arcs = [(a["arc_id"], a["from_node"], a["to_node"], int(a["capacity"]), float(a.get("cost", 0)))
            for a in instance["network"]["arcs"]]
    comms = [(c["commodity_id"], c["origin"], c["destination"], int(c["demand"]),
              float(c["artificial_arc_cost"]) * int(c["demand"])) for c in instance["commodities"]["commodity_list"]]
    return arcs, comms


def _usable(arc, comm):
    _aid, u, v, cap, _cost = arc
    _k, origin, destination, demand, _rej = comm
    return cap >= demand and v != origin and u != destination and origin != destination


def relaxation_model(instance):
    arcs, comms = _parts(instance)
    variables, objective, rows = {}, {}, []
    for comm in comms:
        k, origin, destination, demand, rejection = comm
        r = f"r[{k}]"
        variables[r] = [0, 1, "B"]
        objective[r] = rejection
        usable = [arc for arc in arcs if _usable(arc, comm)]
        for aid, _u, _v, _cap, cost in usable:
            name = f"x[{k},{aid}]"
            variables[name] = [0, 1, "B"]
            if cost:
                objective[name] = cost * demand
        nodes = sorted({origin, destination} | {a[1] for a in usable} | {a[2] for a in usable})
        for node in nodes:
            coefs = {}
            for aid, u, v, _cap, _cost in usable:
                if u == node:
                    coefs[f"x[{k},{aid}]"] = coefs.get(f"x[{k},{aid}]", 0.0) + 1.0
                if v == node:
                    coefs[f"x[{k},{aid}]"] = coefs.get(f"x[{k},{aid}]", 0.0) - 1.0
            supply = 1.0 if node == origin else -1.0 if node == destination else 0.0
            if supply:
                coefs[r] = supply
            rows.append([coefs, supply, supply])
    relaxed, requirements = [], {}
    for aid, _u, _v, cap, _cost in arcs:
        coefs = {f"x[{k},{aid}]": float(demand) for k, _o, _d, demand, _r in comms if f"x[{k},{aid}]" in variables}
        if coefs:
            requirements[len(rows)] = "R2"
            relaxed.append(len(rows))
            rows.append([coefs, None, float(cap)])
    model = {"sense": "minimize", "objective": objective, "constant": 0.0, "variables": variables,
             "constraints": rows}
    return {"model": model, "relaxed": relaxed, "requirements": requirements}


def _arc_prices(instance, prices):
    declared = relaxation_model(instance)
    rows = declared["model"]["constraints"]
    out = {}
    for index in declared["relaxed"]:
        aid = int(next(iter(rows[index][0])).split(",")[1].rstrip("]"))
        out[aid] = float(prices.get(index, prices.get(str(index), 0.0)))
    return out


def _shortest(arcs, comm, price):
    _k, origin, destination, demand, _rej = comm
    out = {}
    for arc in arcs:
        if _usable(arc, comm):
            out.setdefault(arc[1], []).append(arc)
    dist, heap, seen = {origin: 0.0}, [(0.0, origin)], set()
    while heap:
        d, node = heapq.heappop(heap)
        if node in seen:
            continue
        seen.add(node)
        if node == destination:
            return d
        for aid, _u, v, _cap, cost in out.get(node, []):
            nd = d + demand * (cost + price.get(aid, 0.0))
            if nd < dist.get(v, float("inf")):
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return float("inf")


def claimed_bound(instance, prices):
    arcs, comms = _parts(instance)
    price = _arc_prices(instance, prices)
    value = -sum(price.get(aid, 0.0) * cap for aid, _u, _v, cap, _c in arcs)
    for comm in comms:
        value += min(comm[4], _shortest(arcs, comm, price))
    return value


def _first_path_cost(arcs, comm, price):
    """The priced cost of the first path a depth-first search finds (a pool of one path per commodity)."""
    _k, origin, destination, demand, _rej = comm
    stack, seen = [(origin, [])], set()
    while stack:
        node, path = stack.pop()
        if node == destination:
            return sum(demand * (cost + price.get(aid, 0.0)) for aid, _u, _v, _cap, cost in path)
        if node in seen:
            continue
        seen.add(node)
        for arc in arcs:
            if arc[1] == node and _usable(arc, comm):
                stack.append((arc[2], path + [arc]))
    return float("inf")


def pool_bound(instance, prices):
    arcs, comms = _parts(instance)
    price = _arc_prices(instance, prices)
    value = -sum(price.get(aid, 0.0) * cap for aid, _u, _v, cap, _c in arcs)
    for comm in comms:
        value += min(comm[4], _first_path_cost(arcs, comm, price))
    return value


def to_variables(instance, solution):
    """A solution-schema answer as model values (for the feasible-cost check)."""
    arcs, comms = _parts(instance)
    model = relaxation_model(instance)["model"]
    values = {name: 0.0 for name in model["variables"]}
    rows = {row["commodity_id"]: row for row in solution.get("commodities") or []}
    for k, *_rest in comms:
        row = rows.get(k) or {}
        if row.get("rejected", True):
            values[f"r[{k}]"] = 1.0
            continue
        for entry in row.get("path_arcs") or []:
            values[f"x[{k},{entry['arc_id']}]"] = 1.0
    return values
