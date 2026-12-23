import time
_START = time.monotonic()

import math
import random

# TEST ASSET (plan task 11), like tests/search_fixtures/greedy.py: a hand-written reference ALNS solver body for the
# toy pickup-and-delivery fixtures (tests/fixtures/problems/toypdp, toypdpmax). It follows the ALNS contract and
# layout of fora.alns so the framework's checks, development diagnostics and comparison can be exercised offline.
# Standard library only; it never imports fora or an ALNS package and is never submitted.

ALNS_STATS = {}
RECOMPUTE_EVERY = 25  # moves between full recomputations of the current state (drift check)
TOLERANCE = 1e-6
MISSING = 1000.0  # infeasibility weight of a missing mandatory request
BROKEN = 1.0e6  # infeasibility weight of a broken link (never accepted)
INSERT_WINDOW = 12  # stops between a pickup and its delivery that an insertion may span


# ------------------------------------------------------------------ input, validation and objective (fixed)


def _point(value):
    return (float(value[0]), float(value[1]))


def _parse(instance):
    maximize = instance.get("objective") == "max_profit"
    requests = {}
    for row in instance.get("requests") or []:
        requests[int(row["id"])] = {"p": _point(row["pickup"]), "d": _point(row["delivery"]),
                                    "load": float(row.get("load", 0)), "prize": float(row.get("prize", 0)),
                                    "mandatory": bool(row.get("mandatory", True)) or not maximize}
    capacity, limit = instance.get("capacity"), instance.get("max_length")
    return {"requests": requests, "vehicles": max(1, int(instance.get("vehicles", 1))),
            "depot": _point(instance.get("depot") or (0, 0)), "maximize": maximize,
            "capacity": None if capacity is None else float(capacity),
            "max_length": None if limit is None else float(limit), "unit": float(instance.get("cost_per_unit", 1.0))}


def _where(data, stop):
    row = data["requests"][abs(stop)]
    return row["p"] if stop > 0 else row["d"]


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _route_length(data, route):
    here, total = data["depot"], 0.0
    for stop in route:
        there = _where(data, stop)
        total += _dist(here, there)
        here = there
    return total + _dist(here, data["depot"])


def _route_violation(data, route):
    """Complete check of one route: (amount, messages) for broken links, load above capacity, length above limit."""
    amount, messages, picked, load = 0.0, [], set(), 0.0
    for stop in route:
        rid = abs(stop)
        if rid not in data["requests"]:
            return BROKEN, [f"unknown request {rid}"]
        if stop > 0:
            if rid in picked:
                amount += BROKEN
                messages.append(f"pickup {rid} twice")
            picked.add(rid)
            load += data["requests"][rid]["load"]
        else:
            if rid not in picked:
                amount += BROKEN
                messages.append(f"delivery {rid} before its pickup")
            picked.discard(rid)
            load -= data["requests"][rid]["load"]
        if data["capacity"] is not None and load > data["capacity"] + TOLERANCE:
            amount += load - data["capacity"]
            messages.append(f"load {load:g} above capacity")
    if picked:
        amount += BROKEN * len(picked)
        messages.append(f"requests {sorted(picked)[:3]} not delivered")
    if data["max_length"] is not None:
        excess = _route_length(data, route) - data["max_length"]
        if excess > TOLERANCE:
            amount += excess
            messages.append(f"length above max_length by {excess:.6f}")
    return amount, messages


def _validate(data, routes):
    """The complete validator: every hard requirement of the statement on a whole answer. Returns the violations."""
    messages = []
    if len(routes) > data["vehicles"]:
        messages.append("more routes than vehicles")
    seen = {}
    for k, route in enumerate(routes):
        for stop in route:
            seen[stop] = seen.get(stop, 0) + 1
        messages += [f"route {k}: {m}" for m in _route_violation(data, route)[1]]
    messages += [f"stop {s} visited {n} times" for s, n in seen.items() if n > 1]
    for rid, row in data["requests"].items():
        if row["mandatory"] and (seen.get(rid, 0) != 1 or seen.get(-rid, 0) != 1):
            messages.append(f"mandatory request {rid} not served")
    return messages


def _objective(data, routes):
    """The statement's objective recomputed from the decisions."""
    length = sum(_route_length(data, r) for r in routes)
    if not data["maximize"]:
        return length
    served = {s for r in routes for s in r if s > 0}
    return sum(data["requests"][s]["prize"] for s in served) - data["unit"] * length


def _cost(data, objective):
    return -objective if data["maximize"] else objective  # the search minimizes


# ------------------------------------------------------------------ incremental checks and the state (fixed)


def _loads(data, route):
    out, load = [], 0.0
    for stop in route:
        load += data["requests"][abs(stop)]["load"] * (1 if stop > 0 else -1)
        out.append(load)
    return out


def _insert_delta(data, route, rid, i, j):
    """Length change of inserting request rid's pickup before position i and its delivery before position j (j >= i,
    positions of the route before insertion): O(1)."""
    p, d = data["requests"][rid]["p"], data["requests"][rid]["d"]

    def at(k):
        return data["depot"] if k < 0 or k >= len(route) else _where(data, route[k])

    a, b = at(i - 1), at(i)
    if i == j:
        return _dist(a, p) + _dist(p, d) + _dist(d, b) - _dist(a, b)
    c, e = at(j - 1), at(j)
    return _dist(a, p) + _dist(p, b) - _dist(a, b) + _dist(c, d) + _dist(d, e) - _dist(c, e)


def _insert_added(data, route, loads, length, rid, i, j, delta):
    """Infeasibility that inserting rid (pickup before position i, delivery before position j) adds to the route: load
    above capacity on the stops it changes and length above max_length (only the changed part; O(j - i))."""
    q, cap, added = data["requests"][rid]["load"], data["capacity"], 0.0
    if cap is not None:
        base = loads[i - 1] if i > 0 else 0.0
        added += max(0.0, base + q - cap)
        for k in range(i, j):
            added += max(0.0, loads[k] + q - cap) - max(0.0, loads[k] - cap)
        added += max(0.0, (loads[j - 1] if j > i else base) - cap)
    if data["max_length"] is not None:
        limit = data["max_length"]
        added += max(0.0, length + delta - limit) - max(0.0, length - limit)
    return added


def _insert_ok(data, route, loads, length, rid, i, j, delta):
    """Incremental feasibility of that insertion on a feasible route."""
    return _insert_added(data, route, loads, length, rid, i, j, delta) <= TOLERANCE


class _State:
    """Routes with incrementally maintained lengths; `unassigned` holds requests out of every route."""

    def __init__(self, data, routes):
        self.routes = [list(r) for r in routes]
        while len(self.routes) < data["vehicles"]:
            self.routes.append([])
        self.lengths = [_route_length(data, r) for r in self.routes]
        placed = {abs(s) for r in self.routes for s in r}
        self.unassigned = sorted(set(data["requests"]) - placed)

    def copy(self):
        twin = _State.__new__(_State)
        twin.routes = [list(r) for r in self.routes]
        twin.lengths = list(self.lengths)
        twin.unassigned = list(self.unassigned)
        return twin

    def where(self, rid):
        for k, route in enumerate(self.routes):
            if rid in route:
                return k
        return None

    def remove(self, data, rid):
        k = self.where(rid)
        if k is None:
            return
        self.routes[k] = [s for s in self.routes[k] if abs(s) != rid]
        self.lengths[k] = _route_length(data, self.routes[k])
        self.unassigned.append(rid)

    def insert(self, data, rid, k, i, j, delta):
        route = self.routes[k]
        route.insert(j, -rid)
        route.insert(i, rid)
        self.lengths[k] += delta
        if rid in self.unassigned:
            self.unassigned.remove(rid)

    def length(self):
        return sum(self.lengths)

    def objective(self, data):
        if not data["maximize"]:
            return self.length()
        served = {s for r in self.routes for s in r if s > 0}
        return sum(data["requests"][s]["prize"] for s in served) - data["unit"] * self.length()

    def infeasibility(self, data):
        missing = sum(1 for rid in self.unassigned if data["requests"][rid]["mandatory"])
        return MISSING * missing + sum(_route_violation(data, r)[0] for r in self.routes)


def _positions(data, state, rid, feasible_only):
    """Insertions of rid with its delivery at most INSERT_WINDOW stops after its pickup: (cost delta, infeasibility
    added, route, i, j, length delta), the least infeasible and then the cheapest first."""
    out = []
    for k, route in enumerate(state.routes):
        loads, length = _loads(data, route), state.lengths[k]
        for i in range(len(route) + 1):
            for j in range(i, min(len(route), i + INSERT_WINDOW) + 1):
                delta = _insert_delta(data, route, rid, i, j)
                added = _insert_added(data, route, loads, length, rid, i, j, delta)
                if added <= TOLERANCE or not feasible_only:
                    out.append((delta, added if added > TOLERANCE else 0.0, k, i, j, delta))
    out.sort(key=lambda row: (row[1], row[0]))
    return out


def _construct(data):
    """A deliberately poor construction (every request on the first route, in id order): linear time, possibly
    infeasible; the feasibility-first phase repairs it."""
    first = []
    for rid in sorted(data["requests"]):
        first += [rid, -rid]
    return _State(data, [first])


# EVOLVE-BLOCK-START
ALNS_CONFIG = {
    "adaptive": True,
    "weights": {"random_removal": 1.0, "related_removal": 1.0, "worst_removal": 1.0, "bottleneck_removal": 1.0,
                "greedy_repair": 1.0, "regret_repair": 1.0},
    "floor": 0.05,
    "reaction": 0.3,
    "decay": 0.8,
    "segment": 20,
    "remove": [0.1, 0.4],
    "acceptance": {"rule": "threshold", "start": 0.05, "end": 0.0},
    "restart": 150,
    "rewards": {"best": 3.0, "improved": 1.0, "accepted": 0.2, "feasible": 3.0},
    "max_moves": 0,
}


def choose(names, weights, config, rng):
    """Roulette over the weights with the exploration floor."""
    total = sum(weights[n] for n in names) or 1.0
    floor = config["floor"]
    probabilities = [floor / len(names) + (1.0 - floor) * weights[n] / total for n in names]
    pick, acc = rng.random() * sum(probabilities), 0.0
    for name, p in zip(names, probabilities):
        acc += p
        if pick <= acc:
            return name
    return names[-1]


def reward(config, phase, before, after, best, accepted):
    """Feasibility progress before the first answer; direction-correct improvement after it (never negative)."""
    rewards = config["rewards"]
    if phase == "feasibility":
        gain = max(0.0, before - after) / max(before, 1.0)
        return gain + (rewards["feasible"] if best else 0.0)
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
    if rule["rule"] == "annealing":
        temperature = max(1e-9, rule.get("start", 0.05) * (1.0 - progress)) * max(abs(best), 1.0)
        return rng.random() < math.exp(-(trial - current) / temperature)
    return False


def neighbourhood(config, assigned, stale, rng):
    """Requests to remove: a share of the assigned ones that grows while the search is stale, at most 30."""
    low, high = config["remove"]
    share = low + (high - low) * min(1.0, stale / max(1, config["restart"] or 100))
    return max(1, min(assigned, 30, int(round(share * assigned * (0.5 + rng.random())))))


def should_restart(config, stale):
    return config["restart"] > 0 and stale >= config["restart"]


def _assigned(state):
    return [abs(s) for r in state.routes for s in r if s > 0]


def random_removal(data, state, size, rng):
    chosen = _assigned(state)
    rng.shuffle(chosen)
    for rid in chosen[:size]:
        state.remove(data, rid)
    return chosen[:size]


def related_removal(data, state, size, rng):
    chosen = _assigned(state)
    if not chosen:
        return []
    seed = data["requests"][rng.choice(chosen)]
    chosen.sort(key=lambda r: _dist(data["requests"][r]["p"], seed["p"]) + _dist(data["requests"][r]["d"], seed["d"]))
    for rid in chosen[:size]:
        state.remove(data, rid)
    return chosen[:size]


def worst_removal(data, state, size, rng):
    chosen = _assigned(state)

    def saving(rid):
        k = state.where(rid)
        return state.lengths[k] - _route_length(data, [s for s in state.routes[k] if abs(s) != rid])

    chosen.sort(key=lambda r: -saving(r) * (0.8 + 0.4 * rng.random()))
    for rid in chosen[:size]:
        state.remove(data, rid)
    return chosen[:size]


def bottleneck_removal(data, state, size, rng):
    if not any(state.routes):
        return []
    k = max(range(len(state.routes)), key=lambda n: (_route_violation(data, state.routes[n])[0], state.lengths[n]))
    chosen = [abs(s) for s in state.routes[k] if s > 0]
    rng.shuffle(chosen)
    for rid in chosen[:size]:
        state.remove(data, rid)
    return chosen[:size]


def greedy_repair(data, state, removed, rng, feasible_only, deadline):
    order = list(state.unassigned)
    rng.shuffle(order)
    for rid in order:
        if time.monotonic() > deadline:
            return
        _place(data, state, rid, feasible_only)


def regret_repair(data, state, removed, rng, feasible_only, deadline):
    skipped = set()
    while True:
        todo = [rid for rid in state.unassigned if rid not in skipped]
        if not todo or time.monotonic() > deadline:
            return
        rng.shuffle(todo)
        best, pick = None, None
        for rid in todo[:6]:
            options = _positions(data, state, rid, feasible_only)
            if not options:
                skipped.add(rid)
                continue
            regret = options[1][0] - options[0][0] if len(options) > 1 else 1e9
            if best is None or regret > best:
                best, pick = regret, rid
        if pick is not None and not _place(data, state, pick, feasible_only):
            skipped.add(pick)


def _place(data, state, rid, feasible_only):
    row = data["requests"][rid]
    options = _positions(data, state, rid, feasible_only)
    if not options:
        return False
    delta, added, k, i, j, length = options[0]
    if data["maximize"] and not row["mandatory"] and (added > 0 or row["prize"] - data["unit"] * delta <= 0):
        return False  # an optional request only when it pays and fits
    state.insert(data, rid, k, i, j, length)
    return True


REMOVALS = {"random_removal": random_removal, "related_removal": related_removal, "worst_removal": worst_removal,
            "bottleneck_removal": bottleneck_removal}
REPAIRS = {"greedy_repair": greedy_repair, "regret_repair": regret_repair}
# EVOLVE-BLOCK-END


# ------------------------------------------------------------------ the search and its three states (fixed)


def _new_stats(names):
    ALNS_STATS.clear()
    ALNS_STATS.update(operators={n: {"attempted": 0, "accepted": 0, "repaired": 0, "improving": 0, "seconds": 0.0}
                                 for n in names},
                      first_feasible_s=None, first_objective=None, best_objective=None, last_improvement_s=None,
                      moves=0, restarts=0, drift=0, errors=0, start_infeasibility=None, abandoned=[])
    return ALNS_STATS


def _save(data, state, keep, stats):
    """Replace the saved answer only after the complete validator accepts a copy and its objective is recomputed."""
    routes = [list(r) for r in state.routes]
    if _validate(data, routes):
        return False
    objective = _objective(data, routes)
    if keep["saved"] is not None and _cost(data, objective) >= _cost(data, keep["objective"]) - TOLERANCE:
        return False
    keep["saved"], keep["objective"] = routes, objective
    now = time.monotonic() - _START
    if stats["first_feasible_s"] is None:
        stats["first_feasible_s"], stats["first_objective"] = round(now, 6), objective
    stats["best_objective"], stats["last_improvement_s"] = objective, round(now, 6)
    return True


def _search(data, deadline, rng, keep):
    config = ALNS_CONFIG
    weights = {n: float(w) for n, w in config["weights"].items() if n in REMOVALS or n in REPAIRS}
    removals = [n for n in weights if n in REMOVALS]
    repairs = [n for n in weights if n in REPAIRS]
    stats = _new_stats(list(weights))
    current = _construct(data)
    infeasible = current.infeasibility(data)
    stats["start_infeasibility"] = infeasible
    keep["partial"], keep["partial_infeasibility"] = [list(r) for r in current.routes], infeasible
    if infeasible <= TOLERANCE:
        _save(data, current, keep, stats)
    if not removals or not repairs or not data["requests"]:
        return
    memory = {n: [0.0, 0.0] for n in weights}
    segment = {n: [0.0, 0.0] for n in weights}
    stale, idle, failures, begin = 0, 0, 0, time.monotonic()
    banned = set()
    while time.monotonic() < deadline and (not config.get("max_moves") or stats["moves"] < config["max_moves"]):
        stats["moves"] += 1
        phase = "feasibility" if keep["saved"] is None else "optimization"
        if stats["moves"] % RECOMPUTE_EVERY == 0:
            exact = sum(_route_length(data, r) for r in current.routes)
            if abs(exact - current.length()) > TOLERANCE * max(1.0, exact):
                stats["drift"] += 1
                current = _State(data, current.routes)  # discard the estimate: continue from the recomputed state
        left = [n for n in removals if n not in banned] or removals
        right = [n for n in repairs if n not in banned] or repairs
        removal, repair = choose(left, weights, config, rng), choose(right, weights, config, rng)
        trial = current.copy()
        before = current.infeasibility(data) if phase == "feasibility" else _cost(data, current.objective(data))
        start, removed, failed = time.monotonic(), [], False
        try:
            size = neighbourhood(config, len(_assigned(trial)), stale, rng)
            removed = REMOVALS[removal](data, trial, size, rng)
            REPAIRS[repair](data, trial, removed, rng, phase == "optimization", deadline)
        except Exception:
            failed = True
        seconds = time.monotonic() - start
        for name in (removal, repair):
            row = stats["operators"][name]
            row["attempted"] += 1
            row["seconds"] += seconds / 2
            segment[name][1] += seconds / 2
            if row["seconds"] / row["attempted"] > 0.25 * max(1e-9, deadline - begin) and name not in banned:
                banned.add(name)  # too slow for the time window: abandoned, the saved answer is kept
                stats["abandoned"].append(name)
        if failed:
            stats["errors"] += 1
            failures += 1
            stale += 1
            if failures >= 50:
                return  # every move raises: keep the saved answer
            continue
        failures = 0
        idle = idle + 1 if not removed else 0
        if idle > 50:
            return  # no legal neighbourhood left
        trial_infeasible = trial.infeasibility(data)
        complete = trial_infeasible <= TOLERANCE
        if complete:
            for name in (removal, repair):
                stats["operators"][name]["repaired"] += 1
        if phase == "feasibility":
            after = trial_infeasible
            accepted = after <= before
            improved = complete and _save(data, trial, keep, stats)
            if after < keep["partial_infeasibility"]:
                keep["partial"], keep["partial_infeasibility"] = [list(r) for r in trial.routes], after
        else:
            if not complete:
                after, accepted, improved = before, False, False
            else:
                after = _cost(data, trial.objective(data))
                progress = min(1.0, (time.monotonic() - begin) / max(1e-9, deadline - begin))
                accepted = accept(config, before, after, _cost(data, keep["objective"]), progress, rng)
                improved = after < _cost(data, keep["objective"]) - TOLERANCE and _save(data, trial, keep, stats)
        if accepted:
            current = trial
        stale = 0 if improved else stale + 1
        for name in (removal, repair):
            stats["operators"][name]["accepted"] += int(accepted)
            stats["operators"][name]["improving"] += int(improved)
            segment[name][0] += reward(config, phase, before, after, improved, accepted)
        if config["adaptive"] and stats["moves"] % config["segment"] == 0:
            update_weights(weights, memory, segment, config)
            segment = {n: [0.0, 0.0] for n in weights}
        if should_restart(config, stale):
            stats["restarts"] += 1
            stale = 0
            current = _State(data, keep["saved"] if keep["saved"] is not None else keep["partial"])


def solve(instance, time_limit_s, seed=0):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    keep = {"saved": None, "objective": None, "partial": None, "partial_infeasibility": None}
    data = None
    try:
        data = _parse(instance)
        _search(data, deadline, random.Random(seed), keep)
    except Exception:
        ALNS_STATS["errors"] = ALNS_STATS.get("errors", 0) + 1
    if data is None:
        return {"routes": [], "objective_value": 0.0}
    routes = keep["saved"] if keep["saved"] is not None else keep["partial"] or []
    if keep["saved"] is not None and _validate(data, routes):
        routes = keep["partial"] or routes  # never happens: the saved answer was validated when it was kept
    return {"routes": [list(r) for r in routes], "objective_value": _objective(data, routes)}
