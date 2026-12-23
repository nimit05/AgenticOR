"""Reference Lagrangian arc-pricing solver for unsplittable multicommodity flow (test fixture, hand-written: a TEST
ASSET like tests/search_fixtures/greedy.py, never generated, composed into a release or submitted). A solver body:
standard library only, no fora import, inside the safety allowlist, run by the algorithm runtime through
fora.engine.compose.

Prices the shared arc capacities (the coupling constraints). Each commodity chooses between rejection and its shortest
path on individually feasible arcs (capacity at least its demand) under the current prices; prices rise on overloaded
arcs (projected subgradient from zero prices, bounded scaled step). Every priced path enriches the commodity's pool.
Capacities are restored by rerouting (pool paths, then a residual shortest path), rejection, and a restricted master
(an exact search over the pool and rejection, exact for the pool only). Only a fully validated original solution is
kept and returned: the relaxed solution is never output. The Lagrangian value is a lower bound only when every
subproblem of the iteration was solved exactly (a complete Dijkstra over all individually feasible arcs); an
interrupted iteration is guidance only.

run(instance, deadline, *, clock=, shortest=, recover=) -> (solution, trace) exposes the price loop's trace to tests.
"""

import heapq
import math
import time

_START = time.monotonic()

# EVOLVE-BLOCK-START
STEP0 = 1.0
MAX_STEP = 4.0
ITERATIONS = 200
STAGNATION = 40
POOL_LIMIT = 6
MASTER_NODES = 200000
# EVOLVE-BLOCK-END


class _Data:
    def __init__(self, instance):
        self.arcs = [(a["arc_id"], a["from_node"], a["to_node"], int(a["capacity"]), float(a.get("cost", 0)))
                     for a in instance["network"]["arcs"]]
        self.comms = [(c["commodity_id"], c["origin"], c["destination"], int(c["demand"]),
                       float(c["artificial_arc_cost"]) * int(c["demand"]))
                      for c in instance["commodities"]["commodity_list"]]
        self.out = {}
        for j, arc in enumerate(self.arcs):
            self.out.setdefault(arc[1], []).append(j)


def _shortest(data, k, weight, allowed, deadline, clock):
    """(cost, path as arc positions) of the cheapest path of commodity k on the arcs `allowed(j)` under `weight(j)`;
    (inf, None) when unreachable; (None, None) when interrupted by the deadline (not exact)."""
    _cid, origin, destination, _demand, _rej = data.comms[k]
    if origin == destination:
        return math.inf, None
    dist, back, heap, done = {origin: 0.0}, {}, [(0.0, origin)], set()
    while heap:
        if clock() >= deadline:
            return None, None
        d, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        if node == destination:
            path = []
            while node != origin:
                j = back[node]
                path.append(j)
                node = data.arcs[j][1]
            return d, path[::-1]
        for j in data.out.get(node, []):
            if not allowed(j):
                continue
            head = data.arcs[j][2]
            nd = d + weight(j)
            if nd < dist.get(head, math.inf):
                dist[head], back[head] = nd, j
                heapq.heappush(heap, (nd, head))
    return math.inf, None


def _price_loop(data, deadline, clock, shortest):
    m = len(data.arcs)
    prices = [0.0] * m
    pools = [[] for _ in data.comms]
    trace = {"iterations": 0, "bound": None, "valid": 0, "guidance": 0, "stop": "iterations", "history": [],
             "overloaded": []}
    best, since = None, 0
    for it in range(ITERATIONS):
        if clock() >= deadline:
            trace["stop"] = "time"
            break
        load = [0] * m
        value = -sum(prices[j] * data.arcs[j][3] for j in range(m))
        exact = True
        for k, (_cid, _o, _t, demand, rejection) in enumerate(data.comms):
            cost, path = shortest(data, k, lambda j, d=demand: d * (data.arcs[j][4] + prices[j]),
                                  lambda j, d=demand: data.arcs[j][3] >= d, deadline, clock)
            if cost is None:  # interrupted: this iteration's value is no bound
                exact = False
                value += rejection
                continue
            if path is None or rejection <= cost:
                value += rejection
                continue
            value += cost
            for j in path:
                load[j] += demand
            if path not in pools[k] and len(pools[k]) < POOL_LIMIT:
                pools[k].append(path)
        trace["iterations"] += 1
        if not math.isfinite(value):
            trace["stop"] = "numeric"
            break
        if it == 0:
            trace["overloaded"] = [data.arcs[j][0] for j in range(m) if load[j] > data.arcs[j][3]]
        residual = [load[j] - data.arcs[j][3] for j in range(m)]
        direction = [r if (prices[j] > 0 or r > 0) else 0.0 for j, r in enumerate(residual)]
        size = math.sqrt(sum(d * d for d in direction))
        if exact:
            trace["valid"] += 1
            if best is None or value > best + 1e-9:
                best, since = value, 0
                trace["bound"] = value
            else:
                since += 1
        else:
            trace["guidance"] += 1
            since += 1
        trace["history"].append({"value": value, "exact": exact, "residual": size})
        if size == 0.0:
            trace["stop"] = "zero-residual"
            break
        step = min(MAX_STEP, STEP0 / (1.0 + it)) / max(1.0, size)
        prices = [max(0.0, p + step * d) for p, d in zip(prices, direction)]
        if not all(math.isfinite(p) for p in prices):
            trace["stop"] = "numeric"
            break
        if since >= STAGNATION:
            trace["stop"] = "stagnation"
            break
    trace["prices"] = {data.arcs[j][0]: prices[j] for j in range(m) if prices[j] > 0}
    return prices, pools, trace


def _priced(data, k, path, prices):
    demand = data.comms[k][3]
    return sum(demand * (data.arcs[j][4] + prices[j]) for j in path)


def _recover(data, prices, pools, deadline, clock, shortest):
    """Capacity restoration: commodities by rejection cost (highest first) take their cheapest priced pool path that
    fits the residual capacities, else a residual shortest path (reroute), else rejection."""
    residual = [arc[3] for arc in data.arcs]
    routes, steps = {}, {"pool": 0, "reroute": 0, "reject": 0}
    order = sorted(range(len(data.comms)), key=lambda k: (-data.comms[k][4], data.comms[k][3]))
    for k in order:
        demand = data.comms[k][3]
        chosen = None
        for path in sorted(pools[k], key=lambda p: _priced(data, k, p, prices)):
            if all(residual[j] >= demand for j in path):
                chosen, steps["pool"] = path, steps["pool"] + 1
                break
        if chosen is None and clock() < deadline:
            cost, path = shortest(data, k, lambda j, d=demand: d * data.arcs[j][4] + 1e-9,
                                  lambda j, d=demand: residual[j] >= d, deadline, clock)
            if path is not None and cost is not None and data.comms[k][4] > cost:
                chosen, steps["reroute"] = path, steps["reroute"] + 1
                if path not in pools[k]:
                    pools[k].append(path)
        if chosen is None:
            steps["reject"] += 1
        else:
            for j in chosen:
                residual[j] -= demand
        routes[k] = chosen
    return routes, steps


def _master(data, pools, incumbent, deadline, clock):
    """Restricted master: exact depth-first search over each commodity's pool and rejection, all capacities enforced.
    Returns (routes, value, complete); complete means exact FOR THE POOL only, never a global optimality claim."""
    order = sorted(range(len(data.comms)), key=lambda k: -data.comms[k][4])
    residual = [arc[3] for arc in data.arcs]
    best = {"value": incumbent, "routes": None}
    nodes = [0]
    complete = [True]

    def cost_of(k, path):
        return data.comms[k][4] if path is None else data.comms[k][3] * sum(data.arcs[j][4] for j in path)

    def search(i, value, chosen):
        nodes[0] += 1
        if nodes[0] > MASTER_NODES or clock() >= deadline:
            complete[0] = False
            return
        if value >= best["value"]:
            return
        if i == len(order):
            best["value"], best["routes"] = value, dict(chosen)
            return
        k = order[i]
        demand = data.comms[k][3]
        for path in sorted(pools[k], key=lambda p: cost_of(k, p)) + [None]:
            if path is not None and not all(residual[j] >= demand for j in path):
                continue
            for j in path or ():
                residual[j] -= demand
            chosen[k] = path
            search(i + 1, value + cost_of(k, path), chosen)
            for j in path or ():
                residual[j] += demand
            if not complete[0]:
                return

    search(0, 0.0, {})
    return best["routes"], best["value"], complete[0]


def _validate(data, routes):
    """The objective of `routes` when every original constraint holds (each commodity once, rejected or on one directed
    path of existing arcs from its origin to its destination with no arc repeated, every arc capacity), else None."""
    load = [0] * len(data.arcs)
    value = 0.0
    if set(routes) != set(range(len(data.comms))):
        return None
    for k, (_cid, origin, destination, demand, rejection) in enumerate(data.comms):
        path = routes[k]
        if path is None:
            value += rejection
            continue
        node, used = origin, set()
        for j in path:
            if not 0 <= j < len(data.arcs) or j in used or data.arcs[j][1] != node:
                return None
            used.add(j)
            node = data.arcs[j][2]
            load[j] += demand
            value += demand * data.arcs[j][4]
        if node != destination or not path:
            return None
    if any(load[j] > data.arcs[j][3] for j in range(len(data.arcs))):
        return None
    return value


def _render(data, routes, value):
    rows = []
    for k, (cid, _o, _t, _d, _r) in enumerate(data.comms):
        path = routes[k]
        rows.append({"commodity_id": cid, "rejected": path is None,
                     "path_arcs": [] if path is None else [{"from": data.arcs[j][1], "to": data.arcs[j][2],
                                                            "arc_id": data.arcs[j][0]} for j in path]})
    return {"objective_value": value, "commodities": rows}


def run(instance, deadline, *, clock=time.monotonic, shortest=_shortest, recover=_recover):
    data = _Data(instance)
    best_routes = {k: None for k in range(len(data.comms))}  # every commodity rejected: always feasible
    best_value = _validate(data, best_routes)
    trace = {"kept": "rejection"}
    try:
        prices, pools, loop = _price_loop(data, deadline, clock, shortest)
        trace.update(loop)
        routes, steps = recover(data, prices, pools, deadline, clock, shortest)
        trace["recovery"] = steps
        value = _validate(data, routes)
        trace["recovered"] = value
        if value is not None and value < best_value:
            best_routes, best_value, trace["kept"] = routes, value, "recovery"
        master, master_value, complete = _master(data, pools, best_value, deadline, clock)
        trace["master"] = {"complete_for_pool": complete, "value": master_value if master is not None else None}
        if master is not None:
            value = _validate(data, master)
            if value is not None and value < best_value:
                best_routes, best_value, trace["kept"] = master, value, "restricted master"
    except Exception as error:  # the validated answer survives any failure of the price loop or recovery
        trace["error"] = f"{type(error).__name__}: {error}"
    trace["objective"] = best_value
    return _render(data, best_routes, best_value), trace


def solve(instance, time_limit_s):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    solution, _trace = run(instance, deadline)
    return solution
