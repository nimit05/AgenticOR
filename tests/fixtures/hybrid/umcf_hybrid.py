import time
_START = time.monotonic()

import heapq
import math
import random

# TEST ASSET (plan task 13), like tests/fixtures/alns/pdp_alns.py: a hand-written reference HYBRID solver body
# (price-guided ALNS) for the toy unsplittable multicommodity flow fixture (tests/fixtures/problems/toyumcf). It follows
# the ALNS contract and layout of fora.alns with the pricing section of the hybrid variant: arc-capacity prices (the
# approved decomposition of tests/fixtures/relaxation, guidance only) rank the contested arcs, a priced removal frees
# the commodities that load them most, and the priced operators are mixed with unpriced ones (their share of the
# removal choice is capped). Prices are refreshed only when enough time remains; when pricing fails the search goes on
# as the unpriced ALNS and keeps the best validated answer. Standard library only; it never imports fora or an ALNS
# package and is never submitted.

ALNS_STATS = {}
RECOMPUTE_EVERY = 20  # moves between full recomputations of the current state (drift check)
TOLERANCE = 1e-9


# ------------------------------------------------------------------ input, validation and objective (fixed)


def _parse(instance):
    arcs = [(a["arc_id"], int(a["from_node"]), int(a["to_node"]), int(a["capacity"]), float(a.get("cost", 0)))
            for a in instance["network"]["arcs"]]
    comms = [(c["commodity_id"], int(c["origin"]), int(c["destination"]), int(c["demand"]),
              float(c["artificial_arc_cost"]) * int(c["demand"]))
             for c in instance["commodities"]["commodity_list"]]
    out = {}
    for j, arc in enumerate(arcs):
        out.setdefault(arc[1], []).append(j)
    return {"arcs": arcs, "comms": comms, "out": out}


def _validate(data, routes):
    """The complete validator: every commodity once, rejected (None) or on one directed path of existing arcs from its
    origin to its destination with no arc repeated, and every arc capacity. Returns the violations."""
    messages, load = [], [0] * len(data["arcs"])
    if len(routes) != len(data["comms"]):
        return ["not one decision per commodity"]
    for k, (cid, origin, destination, demand, _rejection) in enumerate(data["comms"]):
        path = routes[k]
        if path is None:
            continue
        if not path:
            messages.append(f"commodity {cid}: an empty path")
            continue
        node, used = origin, set()
        for j in path:
            if not 0 <= j < len(data["arcs"]) or j in used or data["arcs"][j][1] != node:
                messages.append(f"commodity {cid}: a broken path")
                break
            used.add(j)
            node = data["arcs"][j][2]
            load[j] += demand
        else:
            if node != destination:
                messages.append(f"commodity {cid}: the path ends at {node}")
    messages += [f"arc {data['arcs'][j][0]} over capacity" for j in range(len(load)) if load[j] > data["arcs"][j][3]]
    return messages


def _objective(data, routes):
    """The statement's objective recomputed from the decisions: rejection costs plus routed arc costs times demand."""
    total = 0.0
    for k, (_cid, _o, _t, demand, rejection) in enumerate(data["comms"]):
        path = routes[k]
        total += rejection if path is None else demand * sum(data["arcs"][j][4] for j in path)
    return total


def _render(data, routes):
    rows = []
    for k, (cid, _o, _t, _d, _r) in enumerate(data["comms"]):
        path = routes[k]
        rows.append({"commodity_id": cid, "rejected": path is None,
                     "path_arcs": [] if path is None else [{"from": data["arcs"][j][1], "to": data["arcs"][j][2],
                                                            "arc_id": data["arcs"][j][0]} for j in path]})
    return {"objective_value": _objective(data, routes), "commodities": rows}


# ------------------------------------------------------------------ incremental checks and the state (fixed)


class _State:
    """One decision per commodity (a list of arc positions, or None: rejected) with incrementally kept arc loads and
    cost. Rejection is always legal, so every state is a complete answer once its loads fit."""

    def __init__(self, data, routes):
        self.routes = [None if r is None else list(r) for r in routes]
        self.load = [0] * len(data["arcs"])
        for k, path in enumerate(self.routes):
            for j in path or ():
                self.load[j] += data["comms"][k][3]
        self.cost = _objective(data, self.routes)

    def copy(self):
        twin = _State.__new__(_State)
        twin.routes = [None if r is None else list(r) for r in self.routes]
        twin.load, twin.cost = list(self.load), self.cost
        return twin

    def cost_of(self, data, k, path):
        demand, rejection = data["comms"][k][3], data["comms"][k][4]
        return rejection if path is None else demand * sum(data["arcs"][j][4] for j in path)

    def fits(self, data, k, path):
        """Incremental check: the path's arcs keep their capacity with commodity k added (O(path))."""
        demand = data["comms"][k][3]
        return all(self.load[j] + demand <= data["arcs"][j][3] for j in path)

    def set(self, data, k, path):
        demand = data["comms"][k][3]
        old = self.routes[k]
        self.cost += self.cost_of(data, k, path) - self.cost_of(data, k, old)
        for j in old or ():
            self.load[j] -= demand
        for j in path or ():
            self.load[j] += demand
        self.routes[k] = None if path is None else list(path)

    def violation(self, data):
        return sum(max(0, self.load[j] - data["arcs"][j][3]) for j in range(len(self.load)))


def _shortest(data, k, weight, allowed, deadline):
    """(cost, path) of the cheapest path of commodity k over the arcs allowed(j) under weight(j); (inf, None) when there
    is none or the deadline passed."""
    _cid, origin, destination, _demand, _rejection = data["comms"][k]
    if origin == destination:
        return math.inf, None
    dist, back, heap, done = {origin: 0.0}, {}, [(0.0, origin)], set()
    while heap:
        if time.monotonic() >= deadline:
            return math.inf, None
        d, node = heapq.heappop(heap)
        if node in done:
            continue
        done.add(node)
        if node == destination:
            path = []
            while node != origin:
                j = back[node]
                path.append(j)
                node = data["arcs"][j][1]
            return d, path[::-1]
        for j in data["out"].get(node, []):
            if not allowed(j):
                continue
            head, nd = data["arcs"][j][2], d + weight(j)
            if nd < dist.get(head, math.inf):
                dist[head], back[head] = nd, j
                heapq.heappush(heap, (nd, head))
    return math.inf, None


def _best_path(data, state, k, deadline):
    """The cheapest path of commodity k on the residual capacities (cost, path); (inf, None) without one."""
    demand = data["comms"][k][3]
    return _shortest(data, k, lambda j: demand * data["arcs"][j][4] + 1e-9,
                     lambda j: state.load[j] + demand <= data["arcs"][j][3], deadline)


def _construct(data, deadline):
    """Greedy construction (the parent's): commodities by rejection cost, highest first, each on its cheapest residual
    path when that is cheaper than rejecting it. Always feasible."""
    state = _State(data, [None] * len(data["comms"]))
    for k in sorted(range(len(data["comms"])), key=lambda k: (-data["comms"][k][4], k)):
        cost, path = _best_path(data, state, k, deadline)
        if path is not None and cost < data["comms"][k][4]:
            state.set(data, k, path)
    return state


# ------------------------------------------------------------------ pricing (fixed: the approved decomposition)


def _price_loop(data, prices, iterations, step0, deadline):
    """Projected subgradient on the arc capacities from `prices` (finite, nonnegative): each commodity chooses between
    rejection and its cheapest priced path on individually feasible arcs. Returns the new prices. Guidance only: no
    bound is claimed and nothing is pruned. Raises ArithmeticError on a non-finite price."""
    prices = list(prices)
    for it in range(max(0, int(iterations))):
        if time.monotonic() >= deadline:
            break
        load = [0] * len(data["arcs"])
        for k, (_cid, _o, _t, demand, rejection) in enumerate(data["comms"]):
            cost, path = _shortest(data, k, lambda j, d=demand: d * (data["arcs"][j][4] + prices[j]),
                                   lambda j, d=demand: data["arcs"][j][3] >= d, deadline)
            if path is not None and cost < rejection:
                for j in path:
                    load[j] += demand
        residual = [load[j] - data["arcs"][j][3] for j in range(len(load))]
        direction = [r if (prices[j] > 0 or r > 0) else 0.0 for j, r in enumerate(residual)]
        size = math.sqrt(sum(d * d for d in direction))
        if size == 0.0:
            break
        step = step0 / (1.0 + it) / max(1.0, size)
        prices = [max(0.0, p + step * d) for p, d in zip(prices, direction)]
        if not all(math.isfinite(p) for p in prices):
            raise ArithmeticError("a non-finite price")
    return prices


def _contested(data, prices):
    """Arc positions with a positive price, the highest first (the contested resources)."""
    return [j for j in sorted(range(len(prices)), key=lambda j: (-prices[j], j)) if prices[j] > 0]


# EVOLVE-BLOCK-START
ALNS_CONFIG = {
    "adaptive": True,
    "weights": {"random_removal": 1.0, "costly_removal": 1.0, "contested_removal": 1.0, "greedy_repair": 1.0,
                "regret_repair": 1.0},
    "floor": 0.05,
    "reaction": 0.3,
    "decay": 0.8,
    "segment": 10,
    "remove": [0.2, 0.6],
    "acceptance": {"rule": "threshold", "start": 0.02, "end": 0.0},
    "restart": 60,
    "rewards": {"best": 3.0, "improved": 1.0, "accepted": 0.2},
    "max_moves": 240,
    "pricing": {"enabled": True, "priced": ["contested_removal"], "share": 0.5,
                "refresh": {"every": 40, "min_left": 0.25}, "iterations": 30, "step": 2.0},
}


def choose(names, weights, config, rng, priced=(), share=1.0):
    """Roulette over the weights with the exploration floor; the priced operators together keep at most `share` of the
    probability (a misleading price cannot monopolize the search)."""
    total = sum(weights[n] for n in names) or 1.0
    floor = config["floor"]
    probabilities = {n: floor / len(names) + (1.0 - floor) * weights[n] / total for n in names}
    mine = sum(p for n, p in probabilities.items() if n in priced)
    rest = 1.0 - mine
    if priced and mine > share and rest > 0:
        probabilities = {n: (p * share / mine if n in priced else p * (1.0 - share) / rest)
                         for n, p in probabilities.items()}
    pick, acc = rng.random() * sum(probabilities.values()), 0.0
    for name in names:
        acc += probabilities[name]
        if pick <= acc:
            return name
    return names[-1]


def reward(config, before, after, best, accepted):
    """Direction-correct improvement (the search minimizes the cost) per move; never negative."""
    rewards = config["rewards"]
    gain = max(0.0, before - after) / max(abs(before), 1.0)
    return gain + (rewards["best"] if best else rewards["improved"] if after < before else
                   rewards["accepted"] if accepted else 0.0)


def update_weights(weights, memory, segment, config):
    """Discount stale rewards, then move each weight toward its reward per second (relative to the best rate)."""
    decay, reaction = config["decay"], config["reaction"]
    for name, (score, seconds) in segment.items():
        memory[name][0] = decay * memory[name][0] + score
        memory[name][1] = decay * memory[name][1] + seconds
    rates = {n: (m[0] / m[1] if m[1] > 0 else 0.0) for n, m in memory.items()}
    top = max(rates.values()) if rates else 0.0
    for name in weights:
        target = rates[name] / top if top > 0 else 1.0
        weights[name] = max(1e-6, (1.0 - reaction) * weights[name] + reaction * target)


def accept(config, current, trial, best, progress, rng):
    rule = config["acceptance"]
    if trial < current:
        return True
    if rule["rule"] == "threshold":
        threshold = rule["start"] + (rule["end"] - rule["start"]) * progress
        return trial <= current + threshold * max(abs(best), 1.0)
    return False


def neighbourhood(config, routed, stale, rng):
    low, high = config["remove"]
    share = low + (high - low) * min(1.0, stale / max(1, config["restart"] or 50))
    return max(1, min(routed, int(round(share * routed * (0.5 + rng.random())))))


def should_restart(config, stale):
    return config["restart"] > 0 and stale >= config["restart"]


def _routed(state):
    return [k for k, path in enumerate(state.routes) if path is not None]


def random_removal(data, state, size, rng, prices):
    chosen = _routed(state)
    rng.shuffle(chosen)
    for k in chosen[:size]:
        state.set(data, k, None)
    return chosen[:size]


def costly_removal(data, state, size, rng, prices):
    chosen = _routed(state)
    chosen.sort(key=lambda k: -state.cost_of(data, k, state.routes[k]) / max(1, data["comms"][k][3])
                * (0.8 + 0.4 * rng.random()))
    for k in chosen[:size]:
        state.set(data, k, None)
    return chosen[:size]


def contested_removal(data, state, size, rng, prices):
    """PRICED: the routed commodities contributing most to the contested arcs (price x demand on their path)."""
    if not prices:
        return []
    chosen = [k for k in _routed(state) if any(prices[j] > 0 for j in state.routes[k])]
    chosen.sort(key=lambda k: -sum(prices[j] for j in state.routes[k]) * data["comms"][k][3]
                * (0.9 + 0.2 * rng.random()))
    for k in chosen[:size]:
        state.set(data, k, None)
    return chosen[:size]


def _free(state, removed):
    return list(dict.fromkeys(list(removed) + [k for k, path in enumerate(state.routes) if path is None]))


def greedy_repair(data, state, removed, rng, deadline):
    """Free commodities by rejection cost, highest first, each on its cheapest residual path when that pays."""
    for k in sorted(_free(state, removed), key=lambda k: (-data["comms"][k][4], rng.random())):
        cost, path = _best_path(data, state, k, deadline)
        if path is not None and cost < data["comms"][k][4]:
            state.set(data, k, path)


def _second(data, state, k, path, deadline):
    """The cost of commodity k's next option: its cheapest residual path avoiding the bottleneck arc of `path` (the one
    with the least residual capacity), or its rejection."""
    demand, rejection = data["comms"][k][3], data["comms"][k][4]
    neck = min(path, key=lambda j: (data["arcs"][j][3] - state.load[j], j))
    cost, other = _shortest(data, k, lambda j: demand * data["arcs"][j][4] + 1e-9,
                            lambda j: j != neck and state.load[j] + demand <= data["arcs"][j][3], deadline)
    return min(rejection, cost) if other is not None else rejection


def regret_repair(data, state, removed, rng, deadline):
    """Free commodities by regret (the cost of their next option minus their cheapest residual path), largest first."""
    todo = _free(state, removed)
    while todo and time.monotonic() < deadline:
        options = []
        for k in todo:
            cost, path = _best_path(data, state, k, deadline)
            if path is None or cost >= data["comms"][k][4]:
                options.append((math.inf, rng.random(), k, None, cost))
                continue
            options.append((-(_second(data, state, k, path, deadline) - cost), rng.random(), k, path, cost))
        options.sort()
        _regret, _r, k, path, cost = options[0]
        if path is not None:
            state.set(data, k, path)
        todo.remove(k)


REMOVALS = {"random_removal": random_removal, "costly_removal": costly_removal, "contested_removal": contested_removal}
REPAIRS = {"greedy_repair": greedy_repair, "regret_repair": regret_repair}
# EVOLVE-BLOCK-END


# ------------------------------------------------------------------ the search and its three states (fixed)


def _new_stats(names, priced, enabled):
    ALNS_STATS.clear()
    ALNS_STATS.update(operators={n: {"attempted": 0, "accepted": 0, "repaired": 0, "improving": 0, "seconds": 0.0}
                                 for n in names},
                      first_feasible_s=None, first_objective=None, best_objective=None, last_improvement_s=None,
                      moves=0, restarts=0, drift=0, errors=0,
                      pricing={"enabled": bool(enabled), "priced": list(priced), "refreshes": 0, "skipped": 0,
                               "failures": 0, "fallback": False, "seconds": 0.0, "contested": []})
    return ALNS_STATS


def _save(data, state, keep, stats):
    """Replace the saved answer only after the complete validator accepts a copy and its objective is recomputed."""
    routes = [None if r is None else list(r) for r in state.routes]
    if _validate(data, routes):
        return False
    objective = _objective(data, routes)
    if keep["saved"] is not None and objective >= keep["objective"] - TOLERANCE:
        return False
    keep["saved"], keep["objective"] = routes, objective
    now = time.monotonic() - _START
    if stats["first_feasible_s"] is None:
        stats["first_feasible_s"], stats["first_objective"] = round(now, 6), objective
    stats["best_objective"], stats["last_improvement_s"] = objective, round(now, 6)
    return True


def _refresh(data, pricing, prices, begin, deadline, stats):
    """New prices from the price loop, only when enough time remains (at least refresh["min_left"] of the search window
    and twice the last pricing pass). Returns (prices, ok): a failure turns pricing off for the rest of the run (the
    unpriced search continues and the saved answer is kept)."""
    record = stats["pricing"]
    now = time.monotonic()
    left, window = deadline - now, max(1e-9, deadline - begin)
    if left < pricing["refresh"]["min_left"] * window or left < 2.0 * record.get("last_s", 0.0):
        record["skipped"] += 1
        return prices, True
    try:
        fresh = _price_loop(data, prices or [0.0] * len(data["arcs"]), pricing["iterations"], pricing["step"], deadline)
        if len(fresh) != len(data["arcs"]) or not all(math.isfinite(v) and v >= 0 for v in fresh):
            raise ArithmeticError("an invalid price vector")
    except Exception:
        record["failures"] += 1
        record["fallback"] = True
        return [], False
    spent = time.monotonic() - now
    record["refreshes"] += 1
    record["seconds"] = round(record["seconds"] + spent, 6)
    record["last_s"] = spent
    record["contested"] = [data["arcs"][j][0] for j in _contested(data, fresh)[:8]]
    return fresh, True


def _search(data, deadline, rng, keep):
    config = ALNS_CONFIG
    pricing = dict(config.get("pricing") or {})
    weights = {n: float(w) for n, w in config["weights"].items() if n in REMOVALS or n in REPAIRS}
    priced = [n for n in (pricing.get("priced") or []) if n in weights]
    enabled = bool(pricing.get("enabled")) and bool(priced)
    stats = _new_stats(list(weights), priced, enabled)
    begin = time.monotonic()
    current = _construct(data, deadline)
    _save(data, current, keep, stats)
    removals = [n for n in weights if n in REMOVALS]
    repairs = [n for n in weights if n in REPAIRS]
    prices = []
    if enabled:
        prices, enabled = _refresh(data, pricing, prices, begin, deadline, stats)
    memory = {n: [0.0, 0.0] for n in weights}
    segment = {n: [0.0, 0.0] for n in weights}
    stale, failures = 0, 0
    while time.monotonic() < deadline and (not config.get("max_moves") or stats["moves"] < config["max_moves"]):
        stats["moves"] += 1
        if stats["moves"] % RECOMPUTE_EVERY == 0:
            exact = _objective(data, current.routes)
            if abs(exact - current.cost) > 1e-6 * max(1.0, exact):
                stats["drift"] += 1
                current = _State(data, current.routes)  # discard the estimate: continue from the recomputed state
        if enabled and stats["moves"] % pricing["refresh"]["every"] == 0:
            prices, enabled = _refresh(data, pricing, prices, begin, deadline, stats)
        left = [n for n in removals if enabled or n not in priced] or removals
        removal = choose(left, weights, config, rng, priced if enabled else (), pricing.get("share", 1.0))
        repair = choose(repairs, weights, config, rng)
        trial = current.copy()
        before = current.cost
        start, failed = time.monotonic(), False
        try:
            size = neighbourhood(config, len(_routed(trial)), stale, rng)
            removed = REMOVALS[removal](data, trial, size, rng, prices if enabled else [])
            REPAIRS[repair](data, trial, removed, rng, deadline)
        except Exception:
            failed = True
        seconds = time.monotonic() - start
        for name in (removal, repair):
            row = stats["operators"][name]
            row["attempted"] += 1
            row["seconds"] += seconds / 2
            segment[name][1] += seconds / 2
        if failed:
            stats["errors"] += 1
            failures += 1
            if failures >= 50:
                return  # every move raises: keep the saved answer
            continue
        failures = 0
        complete = trial.violation(data) == 0
        if complete:
            for name in (removal, repair):
                stats["operators"][name]["repaired"] += 1
        after = trial.cost if complete else before
        progress = min(1.0, (time.monotonic() - begin) / max(1e-9, deadline - begin))
        accepted = complete and accept(config, before, after, keep["objective"], progress, rng)
        improved = complete and after < keep["objective"] - TOLERANCE and _save(data, trial, keep, stats)
        if accepted:
            current = trial
        stale = 0 if improved else stale + 1
        for name in (removal, repair):
            stats["operators"][name]["accepted"] += int(accepted)
            stats["operators"][name]["improving"] += int(improved)
            segment[name][0] += reward(config, before, after, improved, accepted)
        if config["adaptive"] and stats["moves"] % config["segment"] == 0:
            update_weights(weights, memory, segment, config)
            segment = {n: [0.0, 0.0] for n in weights}
        if should_restart(config, stale):
            stats["restarts"] += 1
            stale = 0
            current = _State(data, keep["saved"])


def solve(instance, time_limit_s, seed=0):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    keep = {"saved": None, "objective": None}
    data = None
    try:
        data = _parse(instance)
        _search(data, deadline, random.Random(seed), keep)
    except Exception:
        ALNS_STATS["errors"] = ALNS_STATS.get("errors", 0) + 1
    if data is None:
        return {"objective_value": 0.0, "commodities": []}
    routes = keep["saved"] if keep["saved"] is not None else [None] * len(data["comms"])
    if _validate(data, routes):
        routes = [None] * len(data["comms"])  # never happens: the saved answer was validated when it was kept
    return _render(data, routes)
