def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

def generate_cuts(instance):
    return []

import time
import math
import random
import heapq
from collections import deque


class _SearchTimeout(Exception):
    pass


class _Network:
    __slots__ = (
        "arcs", "commodities", "n", "m", "k", "adj", "rev",
        "tail", "head", "cap", "cost", "source", "target",
        "demand", "penalty", "density", "deadline", "rng",
        "hops", "active", "upper", "best", "best_gain",
        "best_energy", "best_hops", "zero_cost", "tick",
        "dist", "pred", "stamp", "generation"
    )

    def __init__(self, instance, deadline):
        self.deadline = deadline
        self.rng = random.Random(100042)
        self.arcs = instance["network"]["arcs"]
        self.commodities = instance["commodities"]["commodity_list"]

        nodes = instance["network"]["nodes"]
        index = {v: i for i, v in enumerate(nodes)}
        self.n = len(nodes)
        self.m = len(self.arcs)
        self.k = len(self.commodities)

        self.adj = [[] for _ in range(self.n)]
        self.rev = [[] for _ in range(self.n)]
        self.tail = []
        self.head = []
        self.cap = []
        self.cost = []

        for a, arc in enumerate(self.arcs):
            if (a & 1023) == 0 and time.monotonic() >= deadline:
                raise _SearchTimeout
            u = index[arc["from_node"]]
            v = index[arc["to_node"]]
            self.tail.append(u)
            self.head.append(v)
            self.cap.append(arc["capacity"])
            self.cost.append(arc.get("cost", 0))
            if u != v:
                self.adj[u].append(a)
                self.rev[v].append(a)

        self.zero_cost = not any(self.cost)
        self.source = []
        self.target = []
        self.demand = []
        self.penalty = []
        self.density = []

        for i, c in enumerate(self.commodities):
            if (i & 1023) == 0 and time.monotonic() >= deadline:
                raise _SearchTimeout
            d = c["demand"]

            # The official checker treats artificial_arc_cost as a
            # per-bandwidth-unit coefficient, not a total penalty.
            p = d * c["artificial_arc_cost"]

            self.source.append(index[c["origin"]])
            self.target.append(index[c["destination"]])
            self.demand.append(d)
            self.penalty.append(p)
            self.density.append(p / max(1, d))

        self.hops = [1] * self.k
        self.active = []
        self.upper = sum(max(0, p) for p in self.penalty)
        self.best = {}
        self.best_gain = 0
        self.best_energy = 0.0
        self.best_hops = 0

        self.dist = [0.0] * self.n
        self.pred = [-1] * self.n
        self.stamp = [0] * self.n
        self.generation = 0
        self.tick = 0

    def check(self):
        if time.monotonic() >= self.deadline:
            raise _SearchTimeout

    def path_gain(self, k, path):
        if self.zero_cost:
            return self.penalty[k]
        return self.penalty[k] - self.demand[k] * sum(
            self.cost[a] for a in path
        )

    def reconstruct(self, s, t):
        path = []
        pred = self.pred
        tail = self.tail
        while t != s:
            if (len(path) & 127) == 0:
                self.check()
            a = pred[t]
            if a < 0 or len(path) >= self.n:
                return None
            path.append(a)
            t = tail[a]
        path.reverse()
        return tuple(path)

    def bfs(self, k, residual):
        self.check()
        s = self.source[k]
        t = self.target[k]

        # The supplied checker requires a nonempty accepted path and
        # uses an origin-first flow-balance test for identical endpoints.
        if s == t:
            return None

        d = self.demand[k]
        self.generation += 1
        gen = self.generation
        stamp = self.stamp
        pred = self.pred
        head = self.head
        adj = self.adj

        stamp[s] = gen
        queue = deque([s])
        scanned = 0

        while queue:
            if (scanned & 255) == 0:
                self.check()
            u = queue.popleft()
            for a in adj[u]:
                scanned += 1
                if (scanned & 511) == 0:
                    self.check()
                if residual[a] < d:
                    continue
                v = head[a]
                if stamp[v] == gen:
                    continue
                stamp[v] = gen
                pred[v] = a
                if v == t:
                    return self.reconstruct(s, t)
                queue.append(v)
        return None

    def remember(self, state):
        gain = state.gain
        if gain < self.best_gain:
            return False

        if gain == self.best_gain:
            if state.energy > self.best_energy + 1e-10:
                return False
            if (
                abs(state.energy - self.best_energy) <= 1e-10
                and state.hops >= self.best_hops
            ):
                return False

        self.check()
        snapshot = state.paths.copy()
        self.best = snapshot
        self.best_gain = gain
        self.best_energy = state.energy
        self.best_hops = state.hops
        return True


class _State:
    __slots__ = (
        "g", "residual", "users", "paths", "gain", "energy",
        "hops", "log"
    )

    def __init__(self, g):
        self.g = g
        self.residual = g.cap.copy()
        self.users = {}
        self.paths = {}
        self.gain = 0
        self.energy = 0.0
        self.hops = 0
        self.log = []

    def _add(self, k, path):
        g = self.g
        d = g.demand[k]
        r = self.residual
        cap = g.cap
        users = self.users
        energy = self.energy

        for a in path:
            old = r[a]
            u = cap[a]
            if u > 0:
                energy += d * (2 * (u - old) + d) / (u * u)
            r[a] = old - d
            group = users.get(a)
            if group is None:
                users[a] = {k}
            else:
                group.add(k)

        self.paths[k] = path
        self.gain += g.path_gain(k, path)
        self.hops += len(path)
        self.energy = energy

    def _remove(self, k):
        g = self.g
        path = self.paths.pop(k)
        d = g.demand[k]
        r = self.residual
        cap = g.cap
        users = self.users
        energy = self.energy

        for a in path:
            old = r[a]
            u = cap[a]
            if u > 0:
                energy -= d * (2 * (u - old) - d) / (u * u)
            r[a] = old + d
            group = users[a]
            group.remove(k)
            if not group:
                del users[a]

        self.gain -= g.path_gain(k, path)
        self.hops -= len(path)
        self.energy = energy
        return path

    def add(self, k, path):
        self._add(k, path)
        self.log.append((k, None))

    def remove(self, k):
        path = self._remove(k)
        self.log.append((k, path))
        return path

    def mark(self):
        return len(self.log), self.gain, self.energy, self.hops

    def rollback(self, mark):
        length, gain, energy, hops = mark
        while len(self.log) > length:
            k, old = self.log.pop()
            if old is None:
                self._remove(k)
            else:
                self._add(k, old)
        self.gain = gain
        self.energy = energy
        self.hops = hops

    def commit(self):
        self.log.clear()

    @classmethod
    def from_paths(cls, g, paths):
        state = cls(g)
        for i, (k, path) in enumerate(paths.items()):
            if (i & 127) == 0:
                g.check()
            state._add(k, path)
        return state


def _initial_construction(g):
    state = _State(g)

    candidates = [
        k for k in range(g.k)
        if g.penalty[k] > 0
        and g.demand[k] > 0
        and g.source[k] != g.target[k]
    ]

    candidates.sort(
        key=lambda k: (-g.density[k], -g.penalty[k], g.demand[k], k)
    )

    possible = []
    upper = 0
    checkpoint = 0
    try:
        for i, k in enumerate(candidates):
            g.check()
            path = g.bfs(k, state.residual)
            if path is not None:
                g.hops[k] = len(path)
                if g.path_gain(k, path) > 0:
                    state._add(k, path)
                possible.append(k)
                upper += g.penalty[k]
            else:
                # Residual failure alone does not prove impossibility.
                original = g.bfs(k, g.cap)
                if original is not None:
                    g.hops[k] = len(original)
                    possible.append(k)
                    upper += g.penalty[k]

            if i >= checkpoint:
                g.remember(state)
                checkpoint = max(i + 64, 2 * i + 1)

        g.remember(state)
        g.active = possible
        g.upper = upper
        return state

    except _SearchTimeout:
        # This construction uses only feasible, independently selected
        # residual paths, so its partially completed state is feasible.
        if state.gain > g.best_gain:
            g.best = state.paths.copy()
            g.best_gain = state.gain
            g.best_energy = state.energy
            g.best_hops = state.hops
        raise


# EVOLVE-BLOCK-START

_BETAS = (0.0, 0.15, 0.5, 1.5, 4.0, 12.0, 35.0)
_MAX_EVICT = 10
_MAX_CHAIN_DEPTH = 2
_MAX_DESTROY = 40
_MAX_REPAIR = 64
_MAX_CANDIDATE_ROUTES = 3


def _route(g, state, k, beta, soft=False, convex=False,
           noise=0.0, avoid=None, protected=None):
    """Shortest simple path with residual congestion or eviction prices."""
    g.check()

    if not soft and not convex and not noise and not avoid and beta == 0:
        return g.bfs(k, state.residual)

    s = g.source[k]
    t = g.target[k]
    if s == t:
        return None

    d = g.demand[k]
    r = state.residual
    cap = g.cap
    users = state.users
    head = g.head
    adj = g.adj
    density = g.density
    cost = g.cost
    nonzero_cost = not g.zero_cost
    rng = g.rng

    g.generation += 1
    gen = g.generation
    stamp = g.stamp
    dist = g.dist
    pred = g.pred

    stamp[s] = gen
    dist[s] = 0.0
    queue = [(0.0, s)]
    push = heapq.heappush
    pop = heapq.heappop
    scanned = 0
    unit_value = max(1e-9, density[k])

    while queue:
        if (scanned & 255) == 0:
            g.check()
        du, u = pop(queue)
        if du != dist[u]:
            continue
        if u == t:
            return g.reconstruct(s, t)

        for a in adj[u]:
            scanned += 1
            if (scanned & 511) == 0:
                g.check()

            free = r[a]
            capacity = cap[a]
            v = head[a]

            if free < d:
                if not soft or capacity < d:
                    continue

                group = users.get(a)
                if not group:
                    continue

                shortage = d - free
                cheapest = math.inf
                available = 0
                sampled = 0

                for j in group:
                    if (sampled & 127) == 127:
                        g.check()
                    sampled += 1
                    if protected and j in protected:
                        continue
                    available += g.demand[j]
                    cheapest = min(cheapest, density[j])
                    if sampled >= 24 and available >= shortage:
                        break

                if available < shortage:
                    continue

                w = (
                    1.0 + beta * d / (capacity + 1.0)
                    + 2.0
                    + 9.0 * shortage * cheapest
                    / (unit_value * max(1, d))
                    + 2.0 * shortage / max(1, capacity)
                )
            elif convex:
                load = capacity - free
                w = (
                    0.015
                    + 20.0 * d * (2.0 * load + d)
                    / max(1, capacity * capacity)
                    + 0.04 * beta * d / (free - d + 1.0)
                )
            else:
                w = 1.0 + beta * d / (free - d + 1.0)

            if avoid:
                w += avoid.get(a, 0.0)
            if noise:
                w *= 1.0 + noise * rng.random()
            if nonzero_cost:
                w += max(0, cost[a]) * d

            nd = du + w
            if stamp[v] != gen or nd < dist[v] - 1e-13:
                stamp[v] = gen
                dist[v] = nd
                pred[v] = a
                push(queue, (nd, v))

    return None


def _dijkstra(g, k, limit, weight=None, avoid=None, noise=0.0, beta=0.0):
    """Shortest simple path over arcs with limit[a] >= demand."""
    g.check()
    s = g.source[k]
    t = g.target[k]
    if s == t:
        return None
    d = g.demand[k]
    head = g.head
    adj = g.adj
    rng = g.rng
    nonzero = not g.zero_cost
    cost = g.cost
    g.generation += 1
    gen = g.generation
    stamp = g.stamp
    dist = g.dist
    pred = g.pred
    stamp[s] = gen
    dist[s] = 0.0
    queue = [(0.0, s)]
    push = heapq.heappush
    pop = heapq.heappop
    scanned = 0
    while queue:
        du, u = pop(queue)
        if du > dist[u]:
            continue
        if u == t:
            return g.reconstruct(s, t)
        for a in adj[u]:
            scanned += 1
            if (scanned & 1023) == 0:
                g.check()
            free = limit[a]
            if free < d:
                continue
            w = 1.0 if weight is None else weight[a]
            if beta:
                w += beta * d / (free - d + 1.0)
            if avoid:
                w += avoid.get(a, 0.0)
            if noise:
                w *= 1.0 + noise * rng.random()
            if nonzero:
                w += max(0, cost[a]) * d
            v = head[a]
            nd = du + w
            if stamp[v] != gen or nd < dist[v] - 1e-12:
                stamp[v] = gen
                dist[v] = nd
                pred[v] = a
                push(queue, (nd, v))
    return None


def _priority_order(g, candidates, mode, noise=0.0):
    g.check()
    rng = g.rng
    scores = []
    density = g.density
    penalty = g.penalty
    hops = g.hops
    demand = g.demand

    for i, k in enumerate(candidates):
        if (i & 511) == 0:
            g.check()

        h = max(1, hops[k])

        if mode == 0:
            score = density[k]
        elif mode == 1:
            score = penalty[k]
        elif mode == 2:
            score = density[k] / h
        elif mode == 3:
            score = penalty[k] / math.sqrt(h * max(1, demand[k]))
        elif mode == 4:
            score = density[k] / math.sqrt(h)
        elif mode == 5:
            score = penalty[k] / h
        else:
            score = density[k] * math.sqrt(max(1, demand[k]))

        if noise:
            score *= math.exp(noise * (2.0 * rng.random() - 1.0))
        scores.append((-score, -penalty[k], k))

    scores.sort()
    g.check()
    return [item[2] for item in scores]


def _insert(g, state, k, beta, noise=0.0):
    if k in state.paths:
        return False

    path = _route(g, state, k, beta, noise=noise)
    if path is None or g.path_gain(k, path) <= 0:
        return False

    state.add(k, path)
    return True


def _multistart(g, mode, beta, perturbation):
    state = _State(g)
    order = _priority_order(g, g.active, mode, perturbation)
    checkpoint = 128

    for i, k in enumerate(order):
        g.check()
        path = _route(
            g, state, k, beta,
            noise=0.12 if perturbation > 0 else 0.0
        )
        if path is not None and g.path_gain(k, path) > 0:
            state._add(k, path)

        if i >= checkpoint:
            if state.gain > g.best_gain:
                g.remember(state)
            checkpoint *= 2

    g.remember(state)
    return state


def _better(state, mark):
    _, gain, energy, hops = mark
    return (
        state.gain > gain
        or (
            state.gain == gain
            and (
                state.energy < energy - 1e-9
                or (
                    abs(state.energy - energy) <= 1e-9
                    and state.hops < hops
                )
            )
        )
    )


def _smooth(g, state, budget, beta):
    """Reroute accepted paths without sacrificing earned revenue."""
    if not state.paths:
        return 0

    rng = g.rng
    keys = list(state.paths)
    if len(keys) > budget:
        keys = rng.sample(keys, budget)
    else:
        rng.shuffle(keys)

    improved = 0

    for k in keys:
        g.check()
        mark = state.mark()
        old = state.remove(k)
        path = _route(
            g, state, k, beta,
            convex=True,
            noise=0.08 if rng.random() < 0.35 else 0.0
        )
        if path is None or path == old:
            state.rollback(mark)
            continue

        state.add(k, path)
        if _better(state, mark):
            state.commit()
            improved += 1
        else:
            state.rollback(mark)

    g.remember(state)
    return improved


def _eviction_set(g, state, k, path, protected, limit, jitter):
    """Greedy weighted covering of all capacity deficits on a path."""
    d = g.demand[k]
    r = state.residual
    users = state.users
    demand = g.demand
    penalty = g.penalty
    rng = g.rng

    deficits = {}
    incidence = {}

    for i, a in enumerate(path):
        if (i & 63) == 0:
            g.check()
        shortage = d - r[a]
        if shortage <= 0:
            continue

        deficits[a] = shortage
        group = users.get(a)
        if not group:
            return None

        available = 0
        for jn, j in enumerate(group):
            if (jn & 255) == 0:
                g.check()
            if j in protected:
                continue
            available += demand[j]
            incidence.setdefault(j, []).append(a)
        if available < shortage:
            return None

    if not deficits:
        return []

    selected = []
    factors = {}

    if jitter:
        for i, j in enumerate(incidence):
            if (i & 255) == 0:
                g.check()
            factors[j] = 1.0 + jitter * (rng.random() - 0.5)

    while deficits:
        g.check()
        if len(selected) >= limit:
            return None

        winner = None
        best_key = None

        for i, (j, touched) in enumerate(incidence.items()):
            if (i & 127) == 0:
                g.check()

            dj = demand[j]
            relief = 0
            covered = 0

            for a in touched:
                needed = deficits.get(a, 0)
                if needed > 0:
                    relief += min(dj, needed)
                    covered += 1

            if relief <= 0:
                continue

            loss = penalty[j]
            if not g.zero_cost:
                loss = g.path_gain(j, state.paths[j])

            score = loss * factors.get(j, 1.0) / relief
            key = (score, -covered, loss, j)

            if best_key is None or key < best_key:
                best_key = key
                winner = j

        if winner is None:
            return None

        selected.append(winner)
        dj = demand[winner]

        for a in incidence.pop(winner):
            if a in deficits:
                left = deficits[a] - dj
                if left <= 0:
                    del deficits[a]
                else:
                    deficits[a] = left

    return selected


def _candidate_moves(g, state, k, protected, count, limit):
    rng = g.rng
    moves = []
    seen = set()
    avoid = {}

    for i in range(count):
        g.check()
        beta = (0.25, 1.5, 6.0)[i % 3]
        path = _route(
            g, state, k, beta, soft=True,
            noise=0.0 if i == 0 else 0.35,
            avoid=avoid,
            protected=protected
        )

        if path is None:
            break

        if path not in seen:
            seen.add(path)
            blockers = _eviction_set(
                g, state, k, path, protected, limit,
                0.0 if i == 0 else 0.45
            )
            if blockers is not None:
                loss = sum(g.penalty[j] for j in blockers)
                moves.append((loss, len(blockers), len(path), path, blockers))

        congested = [a for a in path if state.residual[a] < g.demand[k]]
        if not congested:
            break

        for a in congested:
            avoid[a] = avoid.get(a, 0.0) + 3.0 + 8.0 * rng.random()

        if path:
            a = rng.choice(path)
            avoid[a] = avoid.get(a, 0.0) + 5.0

    moves.sort(key=lambda x: (x[0], x[1], x[2]))
    return moves


def _chain(g, state, k, depth, protected, budget):
    """Bounded recursive ejection, with transactional backtracking."""
    g.check()
    if k in state.paths:
        return True

    if budget[0] <= 0:
        return False
    budget[0] -= 1

    rng = g.rng
    if _insert(g, state, k, rng.choice(_BETAS), noise=0.08):
        return True

    if depth <= 0:
        return False

    moves = _candidate_moves(
        g, state, k, protected,
        2 if depth > 1 else 1,
        min(4, _MAX_EVICT)
    )

    for loss, _, _, path, blockers in moves:
        g.check()
        if budget[0] <= 0:
            break
        if loss > 3 * g.penalty[k] and depth == 1:
            continue

        mark = state.mark()
        for j in blockers:
            g.check()
            state.remove(j)
        state.add(k, path)

        locked = protected | {k}
        order = sorted(blockers, key=lambda j: -g.penalty[j])

        for j in order:
            g.check()
            if j in state.paths:
                locked.add(j)
                continue
            if _chain(g, state, j, depth - 1, locked, budget):
                locked.add(j)

        if state.gain >= mark[1]:
            return True

        state.rollback(mark)

    return False


def _try_exchange(g, state, k, extras, chain_depth):
    g.check()

    if k in state.paths:
        return False

    rng = g.rng
    if _insert(g, state, k, rng.choice(_BETAS)):
        state.commit()
        g.remember(state)
        return True

    moves = _candidate_moves(
        g, state, k, set(),
        _MAX_CANDIDATE_ROUTES, _MAX_EVICT
    )

    if not moves:
        return False

    base = state.mark()
    best_move = None
    best_key = None

    for _, _, _, path, blockers in moves:
        g.check()

        for trial in range(3):
            g.check()
            mark = state.mark()

            for j in blockers:
                g.check()
                state.remove(j)
            state.add(k, path)

            if trial == 0:
                order = sorted(blockers, key=lambda j: -g.penalty[j])
                order.extend(extras[:8])
            elif trial == 1:
                order = _priority_order(
                    g, blockers + extras[:12], 2, 0.25
                )
            else:
                order = _priority_order(
                    g, blockers + extras[:20],
                    rng.randrange(7), 0.75
                )

            beta = rng.choice(_BETAS)
            pending = []
            locked = {k}

            for j in order:
                g.check()
                if j == k or j in state.paths:
                    continue
                if _insert(g, state, j, beta, noise=0.1 * trial):
                    if j in blockers:
                        locked.add(j)
                elif j in blockers:
                    pending.append(j)

            if trial == 2 and pending and chain_depth > 0:
                chain_budget = [10]
                pending.sort(key=lambda j: -g.penalty[j])
                for j in pending[:3]:
                    g.check()
                    if _chain(g, state, j, chain_depth, locked, chain_budget):
                        locked.add(j)

            if _better(state, base):
                key = (state.gain, -state.energy, -state.hops)
                if best_key is None or key > best_key:
                    best_key = key
                    changed = {
                        j for j, old in state.log[base[0]:]
                    }
                    best_move = {
                        j: state.paths.get(j) for j in changed
                    }

                if state.gain > g.best_gain:
                    g.remember(state)

            state.rollback(mark)

            if best_key is not None and best_key[0] >= g.upper:
                break

        if best_key is not None and best_key[0] >= g.upper:
            break

    if best_move is None:
        return False

    for j in best_move:
        g.check()
        if j in state.paths:
            state.remove(j)

    for j, path in best_move.items():
        g.check()
        if path is not None:
            state.add(j, path)

    state.commit()
    g.remember(state)
    return True


def _destroy_repair(g, state, rejected, temperature, intensity):
    """Destroy an overlapping neighborhood and rebuild it several ways."""
    g.check()
    rng = g.rng
    accepted = list(state.paths)

    if not accepted:
        return False

    fraction = rng.uniform(0.05, 0.20)
    size = min(
        len(accepted), _MAX_DESTROY,
        max(1, int(len(accepted) * fraction * intensity + 0.5))
    )

    chosen = set()
    mode = rng.randrange(4)

    if mode == 0 and rejected:
        target = rng.choice(rejected[:min(12, len(rejected))])
        path = _route(
            g, state, target, rng.choice(_BETAS),
            soft=True, noise=0.3
        )
        if path:
            candidates = set()
            for a in path:
                g.check()
                if state.residual[a] < g.demand[target]:
                    candidates.update(state.users.get(a, ()))
            if candidates:
                ranked = sorted(
                    candidates,
                    key=lambda j: g.density[j] * (0.5 + rng.random())
                )
                chosen.update(ranked[:size])

    elif mode in (1, 2) and state.users:
        anchors = rng.sample(accepted, min(8, len(accepted)))
        arcs = []
        for j in anchors:
            g.check()
            arcs.extend(state.paths[j])

        if arcs:
            if mode == 1:
                pivot = min(
                    arcs,
                    key=lambda a: (
                        state.residual[a] / max(1, g.cap[a])
                        + rng.random() * 0.15
                    )
                )
            else:
                pivot = rng.choice(arcs)

            group = list(state.users.get(pivot, ()))
            rng.shuffle(group)
            chosen.update(group[:size])

    if chosen and len(chosen) < size:
        seed = rng.choice(tuple(chosen))
        path = state.paths[seed]
        for a in path:
            g.check()
            group = state.users.get(a)
            if group:
                for j in group:
                    chosen.add(j)
                    if len(chosen) >= size:
                        break
            if len(chosen) >= size:
                break

    if len(chosen) < size:
        for j in rng.sample(accepted, min(len(accepted), size * 2 + 2)):
            g.check()
            chosen.add(j)
            if len(chosen) >= size:
                break

    released = list(chosen)
    pool = released[:]

    if rejected:
        prefix = rejected[:min(16, len(rejected))]
        pool.extend(prefix)
        remainder = rejected[len(prefix):]
        if remainder:
            pool.extend(rng.sample(
                remainder,
                min(len(remainder), max(4, _MAX_REPAIR - len(pool)))
            ))

    original = state.mark()
    best_result = None
    best_key = None

    for trial in range(3):
        g.check()
        for j in released:
            g.check()
            state.remove(j)

        mode = rng.randrange(7)
        beta = rng.choice(_BETAS)
        order = _priority_order(g, pool, mode, rng.uniform(0.15, 1.2))

        if trial == 1 and rejected:
            first = rng.choice(rejected[:min(8, len(rejected))])
            if first in order:
                order.remove(first)
                order.insert(0, first)

        for j in order:
            g.check()
            if j not in state.paths:
                _insert(g, state, j, beta, noise=0.15 * trial)

        key = (state.gain, -state.energy, -state.hops)
        if best_key is None or key > best_key:
            best_key = key
            best_result = {
                j: state.paths.get(j) for j in pool
            }

        if state.gain > g.best_gain:
            g.remember(state)

        state.rollback(original)

    if best_result is None:
        return False

    difference = best_key[0] - original[1]
    accept = difference > 0

    if difference == 0:
        accept = (
            -best_key[1] < original[2] - 1e-9
            or rng.random() < 0.22
        )
    elif difference < 0 and temperature > 0:
        accept = rng.random() < math.exp(
            max(-50.0, difference / temperature)
        )

    if not accept:
        return False

    for j in released:
        g.check()
        state.remove(j)

    for j, path in best_result.items():
        g.check()
        if path is not None and j not in state.paths:
            state.add(j, path)

    state.commit()
    g.remember(state)
    return True


def _small_exact_repair(g, seconds):
    """Exhaustive, bounded branch and bound for a small active set."""
    if (
        not g.zero_cost
        or not g.active
        or len(g.active) > 40
        or g.n > 100
        or g.m > 260
        or seconds <= 0.01
    ):
        return False

    local_deadline = min(g.deadline, time.monotonic() + seconds)
    state = _State(g)

    class _RepairStop(Exception):
        pass

    def check():
        if time.monotonic() >= local_deadline:
            raise _RepairStop

    order = sorted(
        g.active,
        key=lambda k: (-g.penalty[k], -g.demand[k], -g.hops[k], k)
    )

    length = len(order)
    suffix = [0] * (length + 1)
    for i in range(length - 1, -1, -1):
        check()
        suffix[i] = suffix[i + 1] + g.penalty[order[i]]

    closed = set()
    work = [0]
    arc_budget = 900000
    node_budget = 160000

    def paths(k):
        check()
        s = g.source[k]
        t = g.target[k]
        d = g.demand[k]
        r = state.residual
        adj = g.adj
        head = g.head
        tail = g.tail

        distance = {t: 0}
        queue = deque([t])
        while queue:
            check()
            v = queue.popleft()
            nd = distance[v] + 1
            for a in g.rev[v]:
                work[0] += 1
                if (work[0] & 255) == 0:
                    check()
                    if work[0] > arc_budget:
                        raise _RepairStop
                if r[a] < d:
                    continue
                u = tail[a]
                if u not in distance:
                    distance[u] = nd
                    queue.append(u)

        if s not in distance:
            return

        preferred = g.best.get(k)
        first = {}
        if preferred:
            for a in preferred:
                first[tail[a]] = a

        def outgoing(u):
            check()
            result = [
                a for a in adj[u]
                if r[a] >= d and head[a] in distance
            ]
            result.sort(
                key=lambda a: (
                    a != first.get(u),
                    distance[head[a]],
                    -r[a]
                )
            )
            return result

        visited = {s}
        current = []
        stack = [(s, iter(outgoing(s)))]

        while stack:
            check()
            u, choices = stack[-1]
            a = next(choices, None)

            if a is None:
                stack.pop()
                visited.remove(u)
                if current:
                    current.pop()
                continue

            work[0] += 1
            if work[0] > arc_budget:
                raise _RepairStop

            v = head[a]
            if v in visited:
                continue

            if v == t:
                yield tuple(current) + (a,)
                continue

            visited.add(v)
            current.append(a)
            stack.append((v, iter(outgoing(v))))

    visits = [0]

    def branch(i):
        check()
        visits[0] += 1
        if visits[0] > node_budget:
            raise _RepairStop

        if state.gain + suffix[i] <= g.best_gain:
            return

        if state.gain > g.best_gain:
            g.remember(state)

        if i == length or g.best_gain >= g.upper:
            return

        key = None
        if g.m <= 48 and len(closed) < 24000:
            key = (i, tuple(state.residual), state.gain)
            if key in closed:
                return

        k = order[i]

        for path in paths(k):
            check()
            state._add(k, path)
            branch(i + 1)
            state._remove(k)

            if state.gain + suffix[i] <= g.best_gain:
                return

        if state.gain + suffix[i + 1] > g.best_gain:
            branch(i + 1)

        if key is not None:
            closed.add(key)

    try:
        branch(0)
        return True
    except _RepairStop:
        return False


def _lp_phase(g, seconds):
    """Column generation on the path LP with a valid Lagrangian bound."""
    if not g.zero_cost or not g.active or seconds < 0.2:
        return None
    try:
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except Exception:
        return None

    stop = min(g.deadline, time.monotonic() + seconds)
    act = list(g.active)
    row_of = {k: i for i, k in enumerate(act)}
    nk = len(act)
    cols_k = []
    cols_p = []
    seen = set()

    def add(k, p):
        if p and (k, p) not in seen:
            seen.add((k, p))
            cols_k.append(k)
            cols_p.append(p)

    for k, p in list(g.best.items()):
        if k in row_of:
            add(k, p)
    for i, k in enumerate(act):
        if (i & 63) == 0:
            g.check()
            if time.monotonic() >= stop:
                return None
        if k not in g.best:
            p = g.bfs(k, g.cap)
            if p:
                add(k, p)

    groups = {}
    for k in act:
        groups.setdefault((g.source[k], g.demand[k]), []).append(k)

    bound = math.inf
    xvals = None
    nx_cols = 0
    last_pi = {}
    hp = [0] * g.n
    adj = g.adj
    head = g.head
    cap = g.cap
    stamp = g.stamp
    dist = g.dist
    pred = g.pred
    push = heapq.heappush
    pop = heapq.heappop

    for _iteration in range(400):
        g.check()
        if time.monotonic() >= stop - 0.05 or not cols_k:
            break

        arc_row = {}
        rows = []
        cis = []
        vals = []
        for j in range(len(cols_k)):
            k = cols_k[j]
            rows.append(row_of[k])
            cis.append(j)
            vals.append(1.0)
            d = float(g.demand[k])
            for a in cols_p[j]:
                r = arc_row.get(a)
                if r is None:
                    r = nk + len(arc_row)
                    arc_row[a] = r
                rows.append(r)
                cis.append(j)
                vals.append(d)

        nr = nk + len(arc_row)
        nc = len(cols_k)
        A = coo_matrix((vals, (rows, cis)), shape=(nr, nc)).tocsr()
        b = np.empty(nr)
        b[:nk] = 1.0
        for a, r in arc_row.items():
            b[r] = float(cap[a])
        c = -np.array([float(g.penalty[k]) for k in cols_k])

        tl = stop - time.monotonic()
        if tl < 0.05:
            break
        res = linprog(
            c, A_ub=A, b_ub=b, bounds=(0, None), method="highs",
            options={"time_limit": float(tl)}
        )
        if res.status != 0 or getattr(res, "ineqlin", None) is None:
            break

        marg = res.ineqlin.marginals
        xvals = list(res.x)
        nx_cols = nc
        sigma = [max(0.0, -float(marg[i])) for i in range(nk)]
        pi = {}
        for a, r in arc_row.items():
            v = -float(marg[r])
            if v > 1e-12:
                pi[a] = v

        lag = 0.0
        for a, v in pi.items():
            lag += cap[a] * v

        added = 0
        complete = True

        for (s, d), ks in groups.items():
            if time.monotonic() >= stop:
                complete = False
                break
            g.check()
            g.generation += 1
            gen = g.generation
            stamp[s] = gen
            dist[s] = 0.0
            hp[s] = 0
            heap = [(0.0, 0, s)]
            scanned = 0
            while heap:
                du, hu, u = pop(heap)
                if du != dist[u] or hu != hp[u]:
                    continue
                for a in adj[u]:
                    scanned += 1
                    if (scanned & 1023) == 0:
                        g.check()
                    if cap[a] < d:
                        continue
                    v = head[a]
                    nd = du + pi.get(a, 0.0)
                    nh = hu + 1
                    if (
                        stamp[v] != gen or nd < dist[v]
                        or (nd == dist[v] and nh < hp[v])
                    ):
                        stamp[v] = gen
                        dist[v] = nd
                        hp[v] = nh
                        pred[v] = a
                        push(heap, (nd, nh, v))

            for k in ks:
                t = g.target[k]
                if t == s or stamp[t] != gen:
                    continue
                w = g.penalty[k]
                D = dist[t]
                contrib = w - d * D
                if contrib > 0:
                    lag += contrib
                rc = contrib - sigma[row_of[k]]
                if rc > 1e-7 * max(1.0, w):
                    p = g.reconstruct(s, t)
                    if p:
                        before = len(cols_k)
                        add(k, p)
                        if len(cols_k) > before:
                            added += 1

        if complete:
            bound = min(bound, lag)
            last_pi = pi
        else:
            break

        if added == 0:
            break
        if math.floor(bound + 1e-6 + 1e-9 * abs(bound)) <= g.best_gain:
            break
        if len(cols_k) > 60000:
            break

    if xvals is None:
        xvals = []
    xvals = xvals[:nx_cols] + [0.0] * (len(cols_k) - nx_cols)
    return cols_k, cols_p, xvals, bound, last_pi


def _lp_rounding(g, cols_k, cols_p, xvals):
    order = sorted(
        range(len(cols_k)),
        key=lambda j: (-xvals[j], -g.density[cols_k[j]])
    )
    state = _State(g)
    for i, j in enumerate(order):
        if (i & 255) == 0:
            g.check()
        if xvals[j] < 1e-6:
            break
        k = cols_k[j]
        if k in state.paths:
            continue
        p = cols_p[j]
        d = g.demand[k]
        r = state.residual
        if all(r[a] >= d for a in p):
            state._add(k, p)
    for k in _priority_order(g, g.active, 0, 0.0):
        g.check()
        if k not in state.paths:
            p = g.bfs(k, state.residual)
            if p is not None and g.path_gain(k, p) > 0:
                state._add(k, p)
    g.remember(state)
    return state


def _enumerate(g, k, limit, work_limit):
    s = g.source[k]
    t = g.target[k]
    if s == t:
        return [], True
    d = g.demand[k]
    cap = g.cap
    tail = g.tail
    head = g.head
    dist = {t: 0}
    q = deque([t])
    while q:
        v = q.popleft()
        for a in g.rev[v]:
            if cap[a] < d:
                continue
            u = tail[a]
            if u not in dist:
                dist[u] = dist[v] + 1
                q.append(u)
    if s not in dist:
        return [], True
    outs = {}

    def outgoing(u):
        r = outs.get(u)
        if r is None:
            r = [a for a in g.adj[u] if cap[a] >= d and head[a] in dist]
            r.sort(key=lambda a: dist[head[a]])
            outs[u] = r
        return r

    paths = []
    visited = {s}
    current = []
    stack = [(s, iter(outgoing(s)))]
    work = 0
    while stack:
        work += 1
        if (work & 1023) == 0:
            g.check()
        if work > work_limit:
            return paths, False
        u, it = stack[-1]
        a = next(it, None)
        if a is None:
            stack.pop()
            visited.discard(u)
            if current:
                current.pop()
            continue
        v = head[a]
        if v in visited:
            continue
        if v == t:
            paths.append(tuple(current) + (a,))
            if len(paths) > limit:
                return paths, False
            continue
        visited.add(v)
        current.append(a)
        stack.append((v, iter(outgoing(v))))
    return paths, True


class _Pool:
    def __init__(self, g, cp, scale, enum_work):
        self.g = g
        self.cp = cp
        self.scale = scale
        self.enum_work = enum_work
        self.pool = {}
        self.seen = {}
        self.complete = {}

    def gain(self, k, p):
        return int(round(self.g.path_gain(k, p) * self.scale))

    def add(self, k, p):
        if p is None or not p:
            return False
        s = self.seen.setdefault(k, set())
        if p in s:
            return False
        lst = self.pool.setdefault(k, [])
        if len(lst) >= 64:
            return False
        s.add(p)
        lst.append(p)
        return True

    def diverse(self, k, count, weight=None):
        g = self.g
        rng = g.rng
        avoid = {}
        added = 0
        for it in range(2 * count + 1):
            p = _dijkstra(g, k, g.cap, weight, avoid,
                          0.25 if it else 0.0)
            if p is None:
                break
            if self.add(k, p):
                added += 1
                if added >= count:
                    break
            for a in p:
                avoid[a] = avoid.get(a, 0.0) + 1.0 + rng.random()
        return added

    def ensure(self, k):
        if k in self.complete:
            return
        g = self.g
        self.pool.setdefault(k, [])
        self.seen.setdefault(k, set())
        paths, done = ([], False)
        if self.enum_work > 0:
            paths, done = _enumerate(g, k, 40, self.enum_work)
        if done:
            for p in paths:
                self.add(k, p)
            s = self.seen[k]
            self.complete[k] = all(p in s for p in paths)
        else:
            for p in paths[:3]:
                self.add(k, p)
            have = len(self.pool[k])
            self.diverse(k, 5 if have < 3 else 3)
            self.complete[k] = False
        bp = g.best.get(k)
        if bp is not None:
            self.add(k, bp)


def _load_cp():
    try:
        from ortools.sat.python import cp_model
        return cp_model
    except Exception:
        return None


def _solve_sub(g, P, free, residual, hint, limit, seed, obj_cap=None):
    cp_model = P.cp
    now = time.monotonic()
    limit = min(limit, g.deadline - now - 0.08)
    if limit < 0.03:
        raise _SearchTimeout
    model = cp_model.CpModel()
    entries = []
    arc_terms = {}
    obj_v = []
    obj_c = []
    for k in free:
        d = g.demand[k]
        lits = []
        for p in P.pool.get(k, ()):
            gi = P.gain(k, p)
            if gi <= 0:
                continue
            ok = True
            for a in p:
                if residual[a] < d:
                    ok = False
                    break
            if not ok:
                continue
            v = model.new_bool_var("")
            lits.append(v)
            entries.append((v, k, p))
            obj_v.append(v)
            obj_c.append(gi)
            if d > 0:
                for a in p:
                    t = arc_terms.get(a)
                    if t is None:
                        t = ([], [])
                        arc_terms[a] = t
                    t[0].append(v)
                    t[1].append(int(d))
        if len(lits) > 1:
            model.add_at_most_one(lits)
    g.check()
    for a, (vs, cs) in arc_terms.items():
        if sum(cs) > residual[a]:
            model.add(cp_model.LinearExpr.weighted_sum(vs, cs)
                      <= int(residual[a]))
    if not obj_v:
        return {}, True
    expr = cp_model.LinearExpr.weighted_sum(obj_v, obj_c)
    model.maximize(expr)
    if obj_cap is not None and obj_cap < sum(obj_c):
        model.add(expr <= int(obj_cap))
    for v, k, p in entries:
        model.add_hint(v, 1 if hint.get(k) == p else 0)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.02, limit)
    solver.parameters.num_workers = 2
    solver.parameters.random_seed = seed
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, False
    chosen = {}
    for v, k, p in entries:
        if solver.boolean_value(v):
            if k in chosen:
                return None, False
            chosen[k] = p
    return chosen, status == cp_model.OPTIMAL


def _adopt(g, paths, polish):
    st = _State.from_paths(g, paths)
    for a, r in enumerate(st.residual):
        if r < 0:
            return None
    if polish:
        rej = [k for k in g.active if k not in st.paths]
        rej.sort(key=lambda k: (-g.density[k], -g.penalty[k]))
        for k in rej[:60]:
            g.check()
            p = g.bfs(k, st.residual)
            if p is not None and g.path_gain(k, p) > 0:
                st._add(k, p)
    g.remember(st)
    return st


def _congestion(g, state):
    w = []
    cap = g.cap
    res = state.residual
    for a in range(g.m):
        c = cap[a]
        if c > 0:
            u = (c - res[a]) / c
            w.append(1.0 + 8.0 * u * u)
        else:
            w.append(9.0)
    return w


def _neighborhood(g, P, state, rejected, N, weight, guide=None):
    rng = g.rng
    free = set()
    mode = rng.randrange(4 if guide else 3)
    accepted = list(state.paths)
    users = state.users
    tries = 0
    while len(free) < N and tries < 4 * N + 4:
        tries += 1
        g.check()
        if mode == 0 or not accepted:
            if not rejected:
                break
            if rng.random() < 0.6:
                seed = rng.choice(rejected[:min(15, len(rejected))])
            else:
                seed = rng.choice(rejected)
            P.ensure(seed)
            if rng.random() < 0.5:
                P.diverse(seed, 2, weight)
            free.add(seed)
            d = g.demand[seed]
            pl = P.pool.get(seed, [])
            sample = pl if len(pl) <= 4 else rng.sample(pl, 4)
            for p in sample:
                for a in p:
                    if state.residual[a] < d:
                        for j in users.get(a, ()):
                            if len(free) >= N:
                                break
                            free.add(j)
                if len(free) >= N:
                    break
        elif mode == 1:
            j0 = rng.choice(accepted)
            path = state.paths[j0]
            a = min(path, key=lambda x: (state.residual[x] / max(1, g.cap[x])
                                         + 0.2 * rng.random()))
            for j in users.get(a, ()):
                if len(free) >= N:
                    break
                free.add(j)
            if rejected and len(free) < N:
                free.add(rng.choice(rejected))
        elif mode == 3:
            arcs_g, wts_g, arc_cols = guide
            a = rng.choices(arcs_g, weights=wts_g)[0]
            for j in users.get(a, ()):
                if len(free) >= N:
                    break
                free.add(j)
            added = 0
            for j in arc_cols.get(a, ()):
                if len(free) >= N or added >= max(2, N // 4):
                    break
                if j in state.paths or j in free:
                    continue
                free.add(j)
                added += 1
        else:
            free.add(rng.choice(accepted))
            if rejected and rng.random() < 0.5:
                free.add(rng.choice(rejected))
    if rejected:
        extra = rejected[:min(len(rejected), max(2, N // 4))]
        for k in extra:
            if len(free) >= N + N // 4:
                break
            free.add(k)
    for k in free:
        P.ensure(k)
        if k in state.paths:
            P.add(k, state.paths[k])
            if rng.random() < 0.3:
                P.diverse(k, 1, weight)
    return list(free)


def _heuristic_epoch(g, state, ctx):
    """One epoch of ejection-chain / destroy-repair local search."""
    rng = g.rng
    count = len(g.active)
    ctx["epoch"] += 1
    epoch = ctx["epoch"]
    typical = ctx["typical"]
    frac = min(1.0, (time.monotonic() - ctx["t0"]) / max(0.01, ctx["span"]))

    if epoch == 1 or epoch % 3 == 0:
        budget = min(len(state.paths), max(16, min(100, count // 3 + 1)))
        _smooth(g, state, budget, rng.choice(_BETAS))

    rejected = [k for k in g.active if k not in state.paths]
    if not rejected:
        g.remember(state)
        return state
    rejected.sort(key=lambda k: (-g.penalty[k], -g.density[k], k))

    direct_order = rejected
    if epoch % 3:
        direct_order = _priority_order(g, rejected, rng.randrange(7), 0.22)
    direct_limit = (len(direct_order) if count <= 600
                    else min(len(direct_order), 250))
    for k in direct_order[:direct_limit]:
        g.check()
        if _insert(g, state, k, rng.choice(_BETAS)):
            state.commit()
            if state.gain > g.best_gain:
                g.remember(state)
            if g.best_gain >= g.upper:
                return state

    rejected = [k for k in rejected if k not in state.paths]
    if not rejected:
        g.remember(state)
        return state

    width = min(len(rejected), 10 if count > 400 else 18)
    focus = rejected[:max(1, width // 2)]
    tail = rejected[len(focus):]
    if tail:
        focus.extend(rng.sample(tail, min(len(tail), width - len(focus))))
    if epoch % 2 == 0:
        rng.shuffle(focus)

    stall = ctx["stall"]
    for k in focus:
        g.check()
        if k in state.paths:
            continue
        extras = [j for j in rejected[:24]
                  if j != k and j not in state.paths]
        if len(rejected) > 24 and rng.random() < 0.5:
            sample = rng.sample(rejected[24:], min(8, len(rejected) - 24))
            extras.extend(j for j in sample
                          if j != k and j not in state.paths)
        depth = _MAX_CHAIN_DEPTH if stall >= 1 else 1
        _try_exchange(g, state, k, extras, depth)
        if g.best_gain >= g.upper:
            return state

    g.remember(state)
    if g.best_gain > ctx["last"]:
        ctx["last"] = g.best_gain
        ctx["stall"] = 0
    else:
        ctx["stall"] += 1
    stall = ctx["stall"]

    if stall:
        rejected = [k for k in g.active if k not in state.paths]
        rejected.sort(key=lambda k: -g.penalty[k])
        temperature = (typical * (0.04 + 0.22 * (1.0 - frac))
                       * min(2.0, 0.65 + 0.07 * stall))
        intensity = min(1.6, 0.8 + 0.05 * stall)
        for _ in range(1 + min(2, stall // 5)):
            g.check()
            _destroy_repair(g, state, rejected, temperature, intensity)
            if g.best_gain >= g.upper:
                return state

    if stall and stall % 7 == 0:
        g.check()
        if rng.random() < 0.55:
            state = _State.from_paths(g, g.best)
        else:
            state = _multistart(g, rng.randrange(7), rng.choice(_BETAS),
                                rng.uniform(0.35, 1.5))

    if state.gain < g.best_gain - 3.0 * typical:
        state = _State.from_paths(g, g.best)
    return state


def _bounded(g, seconds, fn, *args):
    """Run fn under a temporary local deadline; real deadline propagates."""
    real = g.deadline
    g.deadline = min(real, time.monotonic() + max(0.01, seconds))
    try:
        return fn(*args)
    except _SearchTimeout:
        if time.monotonic() >= real:
            raise
        return None
    finally:
        g.deadline = real


def _improve(g, initial):
    if not g.active or g.best_gain >= g.upper:
        return
    rng = g.rng
    count = len(g.active)
    t0 = time.monotonic()
    total = g.deadline - t0
    if total < 0.1:
        return

    if count <= 40 and g.n <= 100 and g.m <= 260:
        try:
            if _small_exact_repair(g, min(1.8, max(0.04, total * 0.085))):
                return
        except _SearchTimeout:
            raise
        except Exception:
            pass
    if g.best_gain >= g.upper:
        return

    starts = [(1, 0.0, 0.0), (2, 0.5, 0.0), (0, 2.0, 0.0),
              (4, 6.0, 0.0), (3, 0.15, 0.12), (5, 1.5, 0.25)]
    end = time.monotonic() + 0.06 * total
    for mode, beta, pert in starts:
        g.check()
        if time.monotonic() >= end:
            break
        _multistart(g, mode, beta, pert)
        if g.best_gain >= g.upper:
            return

    cols_k = None
    cols_p = None
    xvals = None
    duals = None
    try:
        rem = g.deadline - time.monotonic()
        info = _lp_phase(g, min(12.0, 0.18 * rem))
        if info is not None:
            cols_k, cols_p, xvals, bound, duals = info
            if math.isfinite(bound):
                ub = int(math.floor(bound + 1e-6 + 1e-9 * abs(bound)))
                ub = max(ub, g.best_gain)
                if ub < g.upper:
                    g.upper = ub
            if g.best_gain < g.upper and xvals:
                _lp_rounding(g, cols_k, cols_p, xvals)
    except _SearchTimeout:
        raise
    except Exception:
        pass
    if g.best_gain >= g.upper:
        return

    values = sorted(g.penalty[k] for k in g.active)
    ctx = {
        "epoch": 0, "stall": 0, "last": g.best_gain,
        "typical": max(1.0, values[len(values) // 2]),
        "t0": time.monotonic(),
        "span": max(0.01, g.deadline - time.monotonic()),
    }

    cp = _load_cp()
    integral = all(float(x).is_integer() for x in g.demand) and \
        all(float(x).is_integer() for x in g.cap)
    if cp is None or not integral:
        state = _State.from_paths(g, g.best)
        while True:
            g.check()
            if g.best_gain >= g.upper:
                return
            state = _heuristic_epoch(g, state, ctx)

    scale = 1
    if not (all(float(x).is_integer() for x in g.penalty)
            and all(float(c).is_integer() for c in g.cost)):
        scale = 1000

    enum_work = 20000 if count <= 300 else (4000 if count <= 2000 else 0)
    P = _Pool(g, cp, scale, enum_work)
    active_set = set(g.active)
    if cols_k:
        for k, p in zip(cols_k, cols_p):
            if k in active_set:
                P.add(k, p)
    for k, p in g.best.items():
        P.add(k, p)

    guide = None
    if duals and cols_k and xvals:
        try:
            lpfrac = {}
            for k, x in zip(cols_k, xvals):
                lpfrac[k] = lpfrac.get(k, 0.0) + x
            top = sorted(duals.items(), key=lambda t: -t[1])[:300]
            if top:
                arc_sets = {a: set() for a, _ in top}
                for i, (k, p) in enumerate(zip(cols_k, cols_p)):
                    if (i & 1023) == 0:
                        g.check()
                    if k not in active_set:
                        continue
                    for a in p:
                        s = arc_sets.get(a)
                        if s is not None:
                            s.add(k)
                arc_cols = {
                    a: sorted(s, key=lambda k: (-lpfrac.get(k, 0.0),
                                                -g.density[k], k))
                    for a, s in arc_sets.items()
                }
                arcs_g = [a for a, _ in top]
                wts_g = [max(1e-9, float(v)) for _, v in top]
                guide = (arcs_g, wts_g, arc_cols)
        except _SearchTimeout:
            raise
        except Exception:
            guide = None

    remaining = g.deadline - time.monotonic()
    build_end = time.monotonic() + 0.2 * remaining
    built_all = True
    for k in sorted(g.active, key=lambda k: -g.penalty[k]):
        if time.monotonic() >= build_end:
            built_all = False
            break
        P.ensure(k)

    nvars = sum(len(v) for v in P.pool.values())
    if built_all and nvars <= 70000:
        remaining = g.deadline - time.monotonic()
        cap_obj = None
        if scale == 1 and g.upper < math.inf:
            cap_obj = int(g.upper)
        try:
            chosen, opt = _solve_sub(
                g, P, list(g.active), list(g.cap), dict(g.best),
                min(0.35 * remaining, 25.0), rng.randrange(1 << 20),
                cap_obj)
        except _SearchTimeout:
            raise
        except Exception:
            chosen, opt = None, False
        if chosen is not None:
            st = _adopt(g, chosen, False)
            if (st is not None and opt
                    and all(P.complete.get(k, False) for k in g.active)
                    and st.gain >= g.best_gain):
                g.upper = g.best_gain
                return
        if g.best_gain >= g.upper:
            return
        _adopt(g, dict(g.best), True)

    state = _State.from_paths(g, g.best)
    N = max(8, min(count, 40))
    sub_limit = 1.5
    lns_stall = 0
    while True:
        g.check()
        if g.best_gain >= g.upper:
            return
        if lns_stall >= 5:
            lns_stall = 0
            hstate = _State.from_paths(g, g.best)
            left = g.deadline - time.monotonic()
            _bounded(g, max(0.3, min(3.0, 0.06 * left)),
                     _heuristic_epoch, g, hstate, ctx)
            for k, p in list(g.best.items()):
                P.add(k, p)
            state = _State.from_paths(g, g.best)
            continue
        if state.gain < g.best_gain or rng.random() < 0.15:
            state = _State.from_paths(g, g.best)
        rejected = [k for k in g.active if k not in state.paths]
        if not rejected:
            return
        rejected.sort(key=lambda k: (-g.penalty[k], -g.density[k]))
        weight = _congestion(g, state)
        free = _neighborhood(g, P, state, rejected, N, weight, guide)
        if not free:
            lns_stall += 1
            continue
        res = list(state.residual)
        hint = {}
        for k in free:
            p = state.paths.get(k)
            if p is not None:
                hint[k] = p
                d = g.demand[k]
                for a in p:
                    res[a] += d
        before = g.best_gain
        ts = time.monotonic()
        chosen, opt = _solve_sub(g, P, free, res, hint, sub_limit,
                                 rng.randrange(1 << 20))
        elapsed = time.monotonic() - ts
        if chosen is not None:
            newp = dict(state.paths)
            for k in free:
                newp.pop(k, None)
            newp.update(chosen)
            st = _adopt(g, newp, True)
            if st is not None and st.gain >= state.gain:
                state = st
            if (opt and len(free) >= count
                    and all(P.complete.get(k, False) for k in g.active)
                    and st is not None and st.gain >= g.best_gain):
                g.upper = g.best_gain
                return
        if g.best_gain > before:
            lns_stall = 0
        else:
            lns_stall += 1
        if opt and elapsed < 0.4 * sub_limit:
            N = min(count, max(N + 1, int(N * 1.2)), 500)
        elif not opt:
            N = max(8, int(N * 0.85))
            sub_limit = min(4.0, sub_limit * 1.1)


# EVOLVE-BLOCK-END


def _all_rejected(instance):
    entries = []
    objective = 0.0

    for c in instance["commodities"]["commodity_list"]:
        entries.append({
            "commodity_id": c["commodity_id"],
            "rejected": True,
            "path_arcs": []
        })
        objective += (
            float(c["artificial_arc_cost"]) * float(c["demand"])
        )

    return {
        "objective_value": objective,
        "commodities": entries
    }


def _build_and_verify(instance, g, paths, finish_deadline):
    """
    Independently reconstruct and verify every output decision.

    The ordered simple-path test is stronger than the checker's binary
    arc-flow conservation test and, in particular, excludes cycles.
    """
    arcs = instance["network"]["arcs"]
    commodities = instance["commodities"]["commodity_list"]
    nodes = set(instance["network"]["nodes"])
    lookup = {}
    loads = {}
    seen_commodities = set()
    entries = []
    objective = 0.0

    for i, arc in enumerate(arcs):
        if (i & 1023) == 0 and time.monotonic() >= finish_deadline:
            return None

        aid = arc["arc_id"]
        if aid in lookup:
            return None
        if arc["from_node"] not in nodes or arc["to_node"] not in nodes:
            return None

        lookup[aid] = arc
        loads[aid] = 0

    if len(paths) > len(commodities):
        return None

    for k in paths:
        if not isinstance(k, int) or k < 0 or k >= len(commodities):
            return None

    for i, c in enumerate(commodities):
        if (i & 127) == 0 and time.monotonic() >= finish_deadline:
            return None

        cid = c["commodity_id"]
        if cid in seen_commodities:
            return None
        seen_commodities.add(cid)

        d = c["demand"]
        path = paths.get(i)

        if path is None:
            entries.append({
                "commodity_id": cid,
                "rejected": True,
                "path_arcs": []
            })
            objective += float(c["artificial_arc_cost"]) * float(d)
            continue

        if not path or c["origin"] == c["destination"]:
            return None

        current = c["origin"]
        visited = {current}
        used_ids = set()
        output_path = []
        balance = {}

        for j, a in enumerate(path):
            if (j & 255) == 0 and time.monotonic() >= finish_deadline:
                return None
            if not isinstance(a, int) or a < 0 or a >= len(arcs):
                return None

            arc = arcs[a]
            aid = arc["arc_id"]

            if aid not in lookup or aid in used_ids:
                return None
            used_ids.add(aid)

            u = arc["from_node"]
            v = arc["to_node"]

            if current != u or v in visited:
                return None
            if lookup[aid]["from_node"] != u:
                return None
            if lookup[aid]["to_node"] != v:
                return None

            visited.add(v)
            current = v

            loads[aid] += d
            if loads[aid] > arc["capacity"] + 1e-5:
                return None

            balance[u] = balance.get(u, 0) + 1
            balance[v] = balance.get(v, 0) - 1

            output_path.append({
                "from": u,
                "to": v,
                "arc_id": aid
            })
            objective += float(arc.get("cost", 0)) * float(d)

        if current != c["destination"]:
            return None

        if balance.get(c["origin"], 0) != 1:
            return None
        if balance.get(c["destination"], 0) != -1:
            return None

        for v, value in balance.items():
            if v != c["origin"] and v != c["destination"] and value != 0:
                return None

        entries.append({
            "commodity_id": cid,
            "rejected": False,
            "path_arcs": output_path
        })

    if len(entries) != len(commodities):
        return None

    for i, (aid, flow) in enumerate(loads.items()):
        if (i & 1023) == 0 and time.monotonic() >= finish_deadline:
            return None
        if flow > float(lookup[aid]["capacity"]) + 1e-5:
            return None

    if not math.isfinite(objective):
        return None

    # Recompute directly from the serialized decisions following the
    # same iteration order and multiplication convention as the checker.
    recomputed = 0.0
    for i, (c, entry) in enumerate(zip(commodities, entries)):
        if (i & 255) == 0 and time.monotonic() >= finish_deadline:
            return None

        if entry["commodity_id"] != c["commodity_id"]:
            return None

        if entry["rejected"]:
            if entry["path_arcs"]:
                return None
            recomputed += (
                float(c["artificial_arc_cost"]) * float(c["demand"])
            )
        else:
            if not entry["path_arcs"]:
                return None
            for arc_entry in entry["path_arcs"]:
                arc = lookup.get(arc_entry["arc_id"])
                if arc is None:
                    return None
                recomputed += float(arc.get("cost", 0)) * float(c["demand"])

    if not math.isfinite(recomputed):
        return None
    if abs(objective - recomputed) > max(1e-6, 1e-10 * abs(recomputed)):
        return None

    return {
        "objective_value": recomputed,
        "commodities": entries
    }


def solve(instance, time_limit_s):
    start = time.monotonic(); deadline = start + 0.8 * time_limit_s - 1.0
    fallback = _all_rejected(instance)

    if time.monotonic() >= deadline:
        return fallback

    search_margin = min(0.8, max(0.04, 0.012 * time_limit_s))
    search_deadline = deadline - search_margin
    finish_deadline = start + max(
        0.0, min(0.95 * time_limit_s, time_limit_s - 0.15)
    )

    g = None
    initial_paths = None

    try:
        g = _Network(instance, search_deadline)
        initial = _initial_construction(g)
        initial_paths = initial.paths.copy()

        if g.active and g.best_gain < g.upper:
            try:
                _improve(g, initial)
            except _SearchTimeout:
                pass
            except Exception:
                # Search neighborhoods are optional; the independently
                # stored incumbent remains available for verification.
                pass

    except _SearchTimeout:
        pass
    except Exception:
        pass

    if g is None:
        return fallback

    result = fallback

    try:
        if g.best and time.monotonic() < finish_deadline:
            candidate = _build_and_verify(
                instance, g, g.best, finish_deadline
            )
            if (
                candidate is not None
                and candidate["objective_value"] <= result["objective_value"]
            ):
                result = candidate
                return result
    except Exception:
        pass

    try:
        if initial_paths and time.monotonic() < finish_deadline:
            candidate = _build_and_verify(
                instance, g, initial_paths, finish_deadline
            )
            if (
                candidate is not None
                and candidate["objective_value"] <= result["objective_value"]
            ):
                result = candidate
    except Exception:
        pass

    return result


if __name__ == "__main__":
    def _fora_main():
        import argparse
        import json

        def plain(value):
            if hasattr(value, "tolist"):  # numpy arrays and scalars
                return value.tolist()
            raise TypeError(f"{type(value).__name__} is not JSON serializable")

        parser = argparse.ArgumentParser()
        for option in ("--problem", "--instance", "--output", "--time-limit"):
            parser.add_argument(option, required=True)
        args = parser.parse_args()
        with open(args.instance) as file:
            instance = json.load(file)
        solution = solve(instance, int(args.time_limit))
        text = json.dumps(solution, default=plain, allow_nan=False, separators=(",", ":"))
        with open(args.output, "w") as file:
            file.write(text)

    _fora_main()
