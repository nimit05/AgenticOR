import time
_START = time.monotonic()

import heapq
import math

# TEST ASSET (plan task 13): the unchanged PARENT of the five-variant development ablation on the toy unsplittable
# multicommodity flow fixture (tests/fixtures/problems/toyumcf). A greedy construction only, the same one the hybrid
# reference solver (umcf_hybrid.py) starts from: commodities by rejection cost, highest first, each on its cheapest
# residual path when that is cheaper than rejecting it. Standard library only; never submitted.


def _parse(instance):
    arcs = [(a["arc_id"], int(a["from_node"]), int(a["to_node"]), int(a["capacity"]), float(a.get("cost", 0)))
            for a in instance["network"]["arcs"]]
    comms = [(c["commodity_id"], int(c["origin"]), int(c["destination"]), int(c["demand"]),
              float(c["artificial_arc_cost"]) * int(c["demand"]))
             for c in instance["commodities"]["commodity_list"]]
    out = {}
    for j, arc in enumerate(arcs):
        out.setdefault(arc[1], []).append(j)
    return arcs, comms, out


def _cheapest(arcs, out, origin, destination, demand, load, deadline):
    dist, back, heap, done = {origin: 0.0}, {}, [(0.0, origin)], set()
    while heap and time.monotonic() < deadline:
        d, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        if node == destination:
            path = []
            while node != origin:
                j = back[node]
                path.append(j)
                node = arcs[j][1]
            return d, path[::-1]
        for j in out.get(node, []):
            if load[j] + demand > arcs[j][3]:
                continue
            nd = d + demand * arcs[j][4] + 1e-9
            if nd < dist.get(arcs[j][2], math.inf):
                dist[arcs[j][2]], back[arcs[j][2]] = nd, j
                heapq.heappush(heap, (nd, arcs[j][2]))
    return math.inf, None


def solve(instance, time_limit_s):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    arcs, comms, out = _parse(instance)
    load = [0] * len(arcs)
    routes = [None] * len(comms)
    for k in sorted(range(len(comms)), key=lambda k: (-comms[k][4], k)):
        _cid, origin, destination, demand, rejection = comms[k]
        if origin == destination:
            continue
        cost, path = _cheapest(arcs, out, origin, destination, demand, load, deadline)
        if path is not None and cost < rejection:
            routes[k] = path
            for j in path:
                load[j] += demand
    total, rows = 0.0, []
    for k, (cid, _o, _t, demand, rejection) in enumerate(comms):
        path = routes[k]
        total += rejection if path is None else demand * sum(arcs[j][4] for j in path)
        rows.append({"commodity_id": cid, "rejected": path is None,
                     "path_arcs": [] if path is None else [{"from": arcs[j][1], "to": arcs[j][2], "arc_id": arcs[j][0]}
                                                           for j in path]})
    return {"objective_value": total, "commodities": rows}
