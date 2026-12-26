def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
_START = time.monotonic()

import math
import random
from collections import deque
from functools import lru_cache

ALNS_STATS = {}
_clock = time.monotonic
_INF = 10**30


class _Expired(Exception):
    pass


def _poll(end):
    if _clock() >= end:
        raise _Expired()


class _Problem:
    def __init__(self, instance):
        self.n = n = int(instance["num_customers"])
        self.cap = int(instance["vehicle_capacity"])
        self.mat = instance["distance_matrix"]
        self.loc = list(range(n + 1)) + list(range(1, n + 1))
        self.d = [0] * (2 * n + 1)
        self.p = [0] * (2 * n + 1)
        self.xy = [(0, 0)] * (n + 1)
        self.xy[0] = (instance["depot"]["x"], instance["depot"]["y"])
        for rec in instance["customers"]:
            i = int(rec["id"])
            self.d[i] = int(rec["delivery_demand"])
            self.p[n + i] = int(rec["pickup_demand"])
            self.xy[i] = (rec["x"], rec["y"])
        self.q = [b - a for a, b in zip(self.d, self.p)]
        self.nodes = tuple(range(1, 2 * n + 1))
        self.zeros = tuple(v for v in self.nodes
                           if not self.d[v] and not self.p[v])
        self.mate = [0] + list(range(n + 1, 2 * n + 1)) + list(range(1, n + 1))
        self.near = None
        self.pool = {}
        self.intra_cache = {}
        self.pair_cache = {}
        self.exact_cache = {}
        self.pool_limit = 20000
        self.end = float("inf")

    def cost(self, seq):
        mat, loc = self.mat, self.loc
        total = 0
        last = 0
        for v in seq:
            b = loc[v]
            total += mat[last][b]
            last = b
        return total + mat[last][0] if seq else 0

    def feasible(self, seq):
        d, q, cap = self.d, self.q, self.cap
        load = sum(d[v] for v in seq)
        if load > cap:
            return False
        for v in seq:
            load += q[v]
            if load > cap or load < 0:
                return False
        return True

    def canonical(self, seq):
        # The published checker forbids n+i -> i. Adjacent co-located
        # roles can always be put in delivery-first order without extra load.
        n = self.n
        seq = tuple(seq)
        out = None
        for k in range(1, len(seq)):
            if seq[k - 1] > n and seq[k - 1] - n == seq[k]:
                if out is None:
                    out = list(seq)
                out[k - 1], out[k] = out[k], out[k - 1]
        return tuple(out) if out is not None else seq


class _Route:
    __slots__ = ("s", "a", "cost", "D", "P", "pd", "pp", "left",
                 "right", "loads", "peak")

    def __init__(self, x, seq):
        s = self.s = x.canonical(seq)
        self.a = a = (0,) + tuple(x.loc[v] for v in s) + (0,)
        d, p, mat = x.d, x.p, x.mat
        pd = [0]
        pp = [0]
        cost = 0
        for i, v in enumerate(s):
            pd.append(pd[-1] + d[v])
            pp.append(pp[-1] + p[v])
            cost += mat[a[i]][a[i + 1]]
        self.cost = cost + mat[a[-2]][0] if s else 0
        self.pd, self.pp = pd, pp
        self.D, self.P = pd[-1], pp[-1]
        loads = [pd[-1] - b + c for b, c in zip(pd, pp)]
        self.loads = loads
        left = []
        high = 0
        for load in loads:
            if load > high:
                high = load
            left.append(x.cap - high)
        self.peak = high
        right = [0] * len(loads)
        high = 0
        for i in range(len(loads) - 1, -1, -1):
            if loads[i] > high:
                high = loads[i]
            right[i] = x.cap - high
        self.left, self.right = left, right


def _route(x, seq):
    r = _Route(x, seq)
    return r if r.peak <= x.cap else None


def _total(routes):
    return sum(r.cost for r in routes)


def _initial(x):
    # Every expanded identifier is mandatory in the published checker,
    # including those whose quantity happens to be zero.
    return tuple(_Route(x, (i, x.n + i)) for i in range(1, x.n + 1))


def _singletons(x):
    return tuple(_Route(x, (v,)) for v in x.nodes)


def _detail(x, v):
    role = "depot" if not v else ("linehaul" if v <= x.n else "backhaul")
    return {
        "node_id": int(v),
        "role": role,
        "type": role,
        "customer_id": int(x.loc[v]),
        "quantity": int(x.d[v] + x.p[v]),
        "delivery": int(x.d[v]),
        "pickup": int(x.p[v]),
    }


def _reconstruct(x, state):
    routes = []
    details = []
    objective = 0
    mat, loc = x.mat, x.loc
    for r in state:
        if not r.s:
            continue
        seq = [0] + list(r.s) + [0]
        routes.append(seq)
        details.append([_detail(x, v) for v in seq])
        for a, b in zip(seq, seq[1:]):
            objective += mat[loc[a]][loc[b]]
    return {
        "objective_value": float(objective),
        "routes": routes,
        "routes_detailed": details,
    }


def _validate(x, answer):
    """Independent replay of the complete, reconstructed solution."""
    try:
        routes = answer["routes"]
        details = answer["routes_detailed"]
        if not isinstance(routes, list) or not isinstance(details, list):
            return None
        if len(routes) != len(details) or (x.n and not routes):
            return None
        seen = bytearray(2 * x.n + 1)
        mat, loc, n = x.mat, x.loc, x.n
        total = 0
        for seq, annotations in zip(routes, details):
            if not isinstance(seq, list) or len(seq) < 3:
                return None
            if seq[0] != 0 or seq[-1] != 0:
                return None
            if len(seq) != len(annotations):
                return None
            delivery = 0
            target_pickup = 0
            for j, v in enumerate(seq):
                if type(v) is not int or v < 0 or v > 2 * n:
                    return None
                if 0 < j < len(seq) - 1:
                    if not v or seen[v]:
                        return None
                    seen[v] = 1
                    delivery += x.d[v]
                    target_pickup += x.p[v]
                if annotations[j] != _detail(x, v):
                    return None
            if delivery < 0 or delivery > x.cap:
                return None
            pickup = 0
            for a, b in zip(seq, seq[1:]):
                if a == b or (a > n and a - n == b):
                    return None
                delivery -= x.d[a]
                pickup += x.p[a]
                if min(delivery, pickup) < 0 or delivery + pickup > x.cap:
                    return None
                total += mat[loc[a]][loc[b]]
            if delivery != 0 or pickup != target_pickup:
                return None
        if seen.count(1) != 2 * n:
            return None
        value = answer["objective_value"]
        if isinstance(value, bool) or not math.isfinite(value):
            return None
        if value != float(total):
            return None
        return total
    except Exception:
        return None


def _audit_state(x, state):
    """Full audit independent of incremental route summaries."""
    try:
        seen = bytearray(2 * x.n + 1)
        value = 0
        for r in state:
            if not r.s:
                return None
            remaining = sum(x.d[v] for v in r.s)
            if remaining > x.cap:
                return None
            collected = 0
            prev = 0
            for v in r.s:
                if type(v) is not int or not 1 <= v <= 2 * x.n or seen[v]:
                    return None
                if prev > x.n and prev - x.n == v:
                    return None
                seen[v] = 1
                value += x.mat[x.loc[prev]][x.loc[v]]
                remaining -= x.d[v]
                collected += x.p[v]
                if remaining < 0 or collected < 0 or remaining + collected > x.cap:
                    return None
                prev = v
            if remaining:
                return None
            value += x.mat[x.loc[prev]][0]
        if seen.count(1) != 2 * x.n:
            return None
        return value
    except Exception:
        return None


def _checkpoint(x, state, incumbent, answer, best_cost):
    if not state and x.n:
        return incumbent, answer, best_cost
    candidate = _reconstruct(x, state)
    value = _validate(x, candidate)
    if value is not None and (answer is None or value < best_cost):
        elapsed = _clock() - _START
        if ALNS_STATS["first_feasible_s"] is None:
            ALNS_STATS["first_feasible_s"] = elapsed
            ALNS_STATS["first_objective"] = value
        ALNS_STATS["best_objective"] = value
        ALNS_STATS["last_improvement_s"] = elapsed
        return tuple(state), candidate, value
    return incumbent, answer, best_cost


def _insertion(x, r, block, limit=_INF):
    """Best contiguous insertion of a single request or a delivery-first pair."""
    mat, loc = x.mat, x.loc
    u, v = loc[block[0]], loc[block[-1]]
    d = x.d[block[0]]
    p = x.p[block[-1]]
    if len(block) == 1:
        d, p = x.d[block[0]], x.p[block[0]]
    if r.D + d > x.cap or r.P + p > x.cap:
        return _INF, -1
    inner = mat[u][v] if len(block) == 2 else 0
    best, index = limit, -1
    a, left, right = r.a, r.left, r.right
    for k in range(len(a) - 1):
        if left[k] < d:
            break
        if right[k] < p:
            continue
        before, after = a[k], a[k + 1]
        delta = mat[before][u] + inner + mat[v][after] - mat[before][after]
        if delta < best:
            best, index = delta, k
    if index < 0:
        return _INF, -1
    return best, index


def _insert_at(x, r, block, k):
    return _route(x, r.s[:k] + block + r.s[k:])


def _cut_feasible(a, i, b, j):
    # Replace A's suffix by B's suffix, and conversely.
    da = a.D - a.pd[i]
    db = b.D - b.pd[j]
    pa, pb = a.pp[i], b.pp[j]
    return (db - da <= a.left[i] and pa - pb <= b.right[j]
            and da - db <= b.left[j] and pb - pa <= a.right[i])


def _make_neighbours(x, end, k):
    n = x.n
    k = min(k, max(0, n - 1))
    near = [()] * (n + 1)
    if not k:
        x.near = near
        return
    if n <= 350:
        for i in range(1, n + 1):
            if i % 16 == 0:
                _poll(end)
            row = x.mat[i]
            near[i] = tuple(sorted((j for j in range(1, n + 1) if j != i),
                                   key=row.__getitem__)[:k])
    else:
        try:
            import numpy as np
            for start in range(1, n + 1, 32):
                _poll(end)
                stop = min(start + 32, n + 1)
                rows = np.asarray(x.mat[start:stop], dtype=np.int64)
                rows[:, 0] = np.iinfo(np.int64).max
                for a in range(stop - start):
                    rows[a, start + a] = np.iinfo(np.int64).max
                ids = np.argpartition(rows, k - 1, axis=1)[:, :k]
                for a, candidates in enumerate(ids):
                    i = start + a
                    near[i] = tuple(sorted(map(int, candidates),
                                           key=lambda j: (x.mat[i][j], j)))
        except _Expired:
            raise
        except Exception:
            import heapq
            for i in range(1, n + 1):
                _poll(end)
                row = x.mat[i]
                near[i] = tuple(heapq.nsmallest(
                    k, (j for j in range(1, n + 1) if i != j),
                    key=row.__getitem__))
    x.near = near


def _split(x, order, end):
    """Linear-time Split using two monotone deques."""
    m = len(order)
    if not m:
        return ()
    mat, loc = x.mat, x.loc
    D = [0] * (m + 1)
    P = [0] * (m + 1)
    Q = [0] * (m + 1)
    f = [0] * (m + 1)
    pred = [0] * (m + 1)
    keys = deque()
    peaks = deque([0])
    lo = 0
    path = 0
    for j in range(1, m + 1):
        if j % 256 == 0:
            _poll(end)
        v = order[j - 1]
        a = loc[v]
        if j > 1:
            path += mat[loc[order[j - 2]]][a]
        D[j] = D[j - 1] + x.d[v]
        P[j] = P[j - 1] + x.p[v]
        Q[j] = P[j] - D[j]
        key = f[j - 1] + mat[0][a] - path
        while keys and keys[-1][0] >= key:
            keys.pop()
        keys.append((key, j - 1))
        while peaks and Q[peaks[-1]] <= Q[j]:
            peaks.pop()
        peaks.append(j)
        while lo < j and D[j] - P[lo] + Q[peaks[0]] > x.cap:
            lo += 1
            while peaks and peaks[0] < lo:
                peaks.popleft()
        while keys and keys[0][1] < lo:
            keys.popleft()
        if not keys:
            return None
        f[j] = path + mat[a][0] + keys[0][0]
        pred[j] = keys[0][1]
    result = []
    j = m
    while j:
        i = pred[j]
        r = _route(x, order[i:j])
        if r is None:
            return None
        result.append(r)
        j = i
    result.reverse()
    return tuple(result)


def _savings(x, end, factor=1.0):
    n, mat = x.n, x.mat
    edges = []
    for i in range(1, n + 1):
        if i % 64 == 0:
            _poll(end)
        for j in x.near[i]:
            if j < i and i in x.near[j]:
                continue
            s = mat[0][i] + mat[0][j] - factor * mat[i][j]
            if s > 0:
                edges.append((-s, i, j))
    _poll(end)
    edges.sort()
    owners = list(range(n + 1))
    paths = {i: (i,) for i in range(1, n + 1)}
    routes = {i: _Route(x, (i, n + i)) for i in range(1, n + 1)}
    for count, (_, i, j) in enumerate(edges):
        if count % 128 == 0:
            _poll(end)
        a, b = owners[i], owners[j]
        if a == b:
            continue
        A, B = paths[a], paths[b]
        if i not in (A[0], A[-1]) or j not in (B[0], B[-1]):
            continue
        ra, rb = routes[a], routes[b]
        if ra.D + rb.D > x.cap or ra.P + rb.P > x.cap:
            continue
        if len(A) + len(B) > 600:
            continue
        if A[-1] != i:
            A = A[::-1]
        if B[0] != j:
            B = B[::-1]
        combined = A + B
        chosen = None
        for path in (combined, combined[::-1]):
            seq = tuple(v for u in path for v in (u, n + u))
            r = _route(x, seq)
            if r is not None and r.cost <= ra.cost + rb.cost:
                chosen = (path, r)
                break
        if chosen is None:
            continue
        if len(paths[a]) < len(paths[b]):
            a, b = b, a
        for v in paths[b]:
            owners[v] = a
        paths[a], routes[a] = chosen
        del paths[b], routes[b]
    return tuple(routes.values())


def _seeds(x, rng, end):
    n = x.n
    if not n:
        return
    xx, yy = x.xy[0]
    angles = sorted(range(1, n + 1),
                    key=lambda i: math.atan2(x.xy[i][1] - yy, x.xy[i][0] - xx))
    for direction in (1, -1):
        _poll(end)
        order = angles[::direction]
        seq = [v for i in order for v in (i, n + i)]
        result = _split(x, seq, end)
        if result:
            yield result
    _poll(end)
    _make_neighbours(x, end, _neighbour_count(x))
    for factor in (1.0, 1.35, 0.75):
        _poll(end)
        yield _savings(x, end, factor)
    for rep in range(min(32, max(6, n // 6))):
        _poll(end)
        offset = rng.randrange(n)
        order = angles[offset:] + angles[:offset]
        if rep & 1:
            order.reverse()
        if rep % 3 == 0:
            # A short delay allows visits on opposite sides of a route cut.
            seq = []
            width = rng.randint(2, 5)
            for k in range(0, n, width):
                part = order[k:k + width]
                seq.extend(part)
                seq.extend(n + i for i in reversed(part))
        else:
            if rep % 3 == 1:
                for k in range(0, n - 1, 5):
                    if rng.random() < 0.5:
                        order[k], order[k + 1] = order[k + 1], order[k]
            seq = [v for i in order for v in (i, n + i)]
        result = _split(x, seq, end)
        if result:
            yield result


def _offer(x, routes):
    if len(x.pool) >= x.pool_limit:
        return
    for r in routes:
        if not r.s or len(r.s) > 180:
            continue
        key = tuple(sorted(r.s))
        old = x.pool.get(key)
        if old is None or old.cost > r.cost:
            x.pool[key] = r
        if len(x.pool) >= x.pool_limit:
            break


# EVOLVE-BLOCK-START
ALNS_CONFIG = {
    "adaptive": True,
    "weights": {
        "random": 1.0,
        "related": 1.0,
        "worst": 1.0,
        "bottleneck": 1.0,
        "route": 1.0,
        "fragment": 1.0,
        "cluster": 1.0,
        "greedy": 1.0,
        "regret2": 1.0,
        "regret3": 1.0,
        "ejection": 1.0,
        "exact": 1.0,
    },
    "floor": 0.035,
    "reaction": 0.24,
    "decay": 0.85,
    "segment": 100,
    "remove": [0.035, 0.16],
    "acceptance": {
        "rule": "simulated_annealing",
        "temperature": 0.075,
        "end_temperature": 0.002,
        "threshold": 0.12,
        "max_loss": 0.035,
    },
    "restart": 2000,
    "max_remove": 36,
    "region_size": 10,
    "neighbours": 26,
    "seed_fraction": 0.095,
    "descent_fraction": 0.16,
    "pool_limit": 20000,
    "pool_period": 13.0,
    "pool_seconds": 2.5,
    "pair_scan": 75,
    "intra_passes": 5,
    "max_stagnant_tiny": 5000,
}

_REMOVALS = ("random", "related", "worst", "bottleneck",
             "route", "fragment", "cluster")
_REPAIRS = ("greedy", "regret2", "regret3", "ejection", "exact")


def _neighbour_count(x):
    return min(ALNS_CONFIG["neighbours"], 12 if x.n > 3000 else 30)


def _roulette(rng, names, weights, cfg):
    floor = max(0.0, min(1.0 / len(names), cfg["floor"]))
    total = sum(max(0.00001, weights[name]) for name in names)
    draw = rng.random()
    for name in names:
        draw -= floor + (1.0 - floor * len(names)) * max(
            0.00001, weights[name]) / total
        if draw <= 0:
            return name
    return names[-1]


def _reward(new_record, improved, accepted, complete):
    if new_record:
        return 12.0
    if improved:
        return 5.0
    if accepted:
        return 1.8
    return 0.2 if complete else 0.0


def _adapt(cfg, weights, rewards, counts, memory):
    for name in weights:
        if counts[name]:
            average = rewards[name] / counts[name]
            memory[name] = (cfg["decay"] * memory[name]
                            + (1.0 - cfg["decay"]) * average)
            target = 0.6 * average + 0.4 * memory[name]
            if cfg["adaptive"]:
                weights[name] = max(
                    0.01, (1.0 - cfg["reaction"]) * weights[name]
                    + cfg["reaction"] * target)
        rewards[name] = 0.0
        counts[name] = 0


def _accept(rng, cfg, value, current, best, scale, progress):
    if value < current:
        return True
    ac = cfg["acceptance"]
    rule = ac["rule"]
    if rule in ("improving", "only_improving", "greedy"):
        return False
    if value == current:
        return rng.random() < 0.85
    if value - best > max(2.0 * scale, ac.get("max_loss", 0.035) * best):
        return False
    if rule in ("threshold", "record", "record_to_record"):
        return value <= best + scale * ac.get("threshold", 0.12) * (1.0 - progress)
    temperature = scale * (
        ac.get("end_temperature", 0.002)
        + (ac.get("temperature", 0.075) - ac.get("end_temperature", 0.002))
        * (1.0 - progress))
    return rng.random() < math.exp(-(value - current) / max(0.01, temperature))


def _restart_due(cfg, stagnant):
    return cfg["restart"] > 0 and stagnant >= cfg["restart"]


def _remove_count(x, cfg, rng, stagnant):
    low, high = cfg["remove"]
    limit = min(cfg["max_remove"], 20 if x.n > 2500 else 40)
    q = int(round(2 * x.n * rng.uniform(low, high)))
    q = min(limit, max(4, q))
    if stagnant > 350:
        q = min(limit, q + rng.randrange(3, 10))
    return min(2 * x.n, q)


def _phase_times(x, deadline, cfg):
    now = _clock()
    reserve = min(3.0, 0.24 + 0.00024 * x.n)
    end = deadline - reserve
    remaining = max(0.0, end - now)
    seeds = now + remaining * cfg["seed_fraction"]
    descent = seeds + remaining * cfg["descent_fraction"]
    return seeds, descent, end


def _region(x, routes, owner, seed_node, rng, cfg):
    root = owner[seed_node]
    limit = min(len(routes), cfg["region_size"] + rng.randrange(4))
    selected = [root]
    used = {root}
    anchors = [x.loc[seed_node]]
    core = routes[root].s
    if len(core) > 1:
        anchors.extend(x.loc[rng.choice(core)] for _ in range(2))
    for anchor in anchors:
        candidates = (anchor,) + (x.near[anchor] if x.near else ())
        for i in candidates:
            for v in (i, i + x.n):
                k = owner[v]
                if k not in used:
                    used.add(k)
                    selected.append(k)
                    if len(selected) >= limit:
                        return selected
            if len(selected) >= max(3, limit * 2 // 3):
                break
    for _ in range(limit * 2):
        if len(selected) >= limit:
            break
        k = rng.randrange(len(routes))
        if k not in used:
            used.add(k)
            selected.append(k)
    return selected


def _destroy(x, state, owner, name, q, rng, cfg, end):
    _poll(end)
    seed_node = rng.choice(x.nodes)
    if name == "bottleneck":
        trials = [rng.randrange(len(state)) for _ in range(min(12, len(state)))]
        root = max(trials, key=lambda k: (state[k].peak, -len(state[k].s)))
        seed_node = rng.choice(state[root].s)
    indices = _region(x, state, owner, seed_node, rng, cfg)
    if name == "random" and len(state) > len(indices):
        for _ in range(min(5, q // 3)):
            idx = rng.randrange(len(state))
            if idx not in indices:
                indices.append(idx)
    region = [state[i] for i in indices]
    all_nodes = [v for r in region for v in r.s]
    if not all_nodes:
        return None
    q = min(q, len(all_nodes))
    # Individual expanded requests are independently serviceable. When a
    # physical pair is selected as a block its two identifiers move together.
    chosen = []
    marked = set()

    def take(v, pair=False):
        if v not in marked:
            marked.add(v)
            chosen.append(v)
        if pair:
            w = x.mate[v]
            if w not in marked and owner[w] in indices:
                marked.add(w)
                chosen.append(w)

    if name == "random":
        for v in rng.sample(all_nodes, q):
            take(v, rng.random() < 0.3)
            if len(chosen) >= q:
                break
    elif name in ("related", "cluster"):
        anchor = x.loc[seed_node]
        row = x.mat[anchor]
        if name == "related":
            cap = max(1, x.cap)
            base = x.d[seed_node] + x.p[seed_node]
            ranking = sorted(all_nodes, key=lambda v:
                             row[x.loc[v]] * (0.7 + 0.6 * rng.random())
                             + 6.0 * abs(x.d[v] + x.p[v] - base) / cap
                             + (0 if owner[v] == owner[seed_node] else 2))
        else:
            ranking = sorted(all_nodes, key=lambda v: row[x.loc[v]])
        for v in ranking:
            take(v, name == "cluster" or rng.random() < 0.28)
            if len(chosen) >= q:
                break
    elif name == "worst":
        ranking = []
        mat = x.mat
        for r in region:
            a = r.a
            for i, v in enumerate(r.s):
                gain = (mat[a[i]][a[i + 1]] + mat[a[i + 1]][a[i + 2]]
                        - mat[a[i]][a[i + 2]])
                if i + 1 < len(r.s) and x.mate[v] == r.s[i + 1]:
                    gain = max(gain, mat[a[i]][a[i + 1]]
                               + mat[a[i + 2]][a[i + 3]] - mat[a[i]][a[i + 3]])
                ranking.append((-(gain + 0.01) * rng.uniform(0.55, 1.45), v))
        ranking.sort()
        for _, v in ranking:
            take(v, True)
            if len(chosen) >= q:
                break
    elif name == "bottleneck":
        ranking = []
        for r in region:
            peak = r.loads.index(r.peak)
            for i, v in enumerate(r.s):
                active = x.p[v] if i < peak else x.d[v]
                score = (active + 0.03) * rng.uniform(0.55, 1.45)
                ranking.append((-score, v))
        ranking.sort()
        for _, v in ranking:
            take(v, rng.random() < 0.18)
            if len(chosen) >= q:
                break
    elif name == "route":
        ordered = list(region)
        if len(ordered) > 1 and rng.random() < 0.6:
            ordered.sort(key=lambda r: (max(r.D, r.P) / max(1, x.cap)
                                         + rng.random() * 0.35))
        for r in ordered:
            if len(r.s) > q * 2:
                start = rng.randrange(len(r.s) - q + 1)
                seq = r.s[start:start + q]
            else:
                seq = r.s
            for v in seq:
                take(v)
            if len(chosen) >= q:
                break
    else:
        for r in region:
            width = min(len(r.s), max(2, q - len(chosen)))
            start = rng.randrange(len(r.s) - width + 1)
            for v in r.s[start:start + width]:
                take(v, rng.random() < 0.2)
            if len(chosen) >= q:
                break

    _poll(end)
    partial = []
    for r in region:
        s = tuple(v for v in r.s if v not in marked)
        if s:
            partial.append(r if len(s) == len(r.s) else _Route(x, s))
    return tuple(indices), tuple(partial), tuple(chosen)


def _make_blocks(x, removed, rng, name):
    waiting = set(removed)
    blocks = []
    pair_rate = 0.75 if name in ("greedy", "exact") else 0.56
    for v in removed:
        if v not in waiting:
            continue
        w = x.mate[v]
        if w in waiting and rng.random() < pair_rate:
            a = x.loc[v]
            blocks.append((a, x.n + a))
            waiting.remove(v)
            waiting.remove(w)
        else:
            blocks.append((v,))
            waiting.remove(v)
    rng.shuffle(blocks)
    return blocks


def _placement_options(x, routes, block, cache, end):
    options = []
    for k, r in enumerate(routes):
        key = (r, block)
        item = cache.get(key)
        if item is None:
            if len(r.s) > 256:
                _poll(end)
            item = _insertion(x, r, block)
            cache[key] = item
        delta, pos = item
        if pos >= 0:
            options.append((delta, k, pos))
    options.append((x.cost(block), len(routes), 0))
    options.sort()
    return options


def _put(x, routes, block, option):
    _, k, pos = option
    if k == len(routes):
        r = _route(x, block)
        if r is None:
            return False
        routes.append(r)
    else:
        r = _insert_at(x, routes[k], block, pos)
        if r is None:
            return False
        routes[k] = r
    return True


def _eject(x, routes, block, ordinary, rng, end):
    best = ordinary[0]
    result = None
    sequence = list(range(len(routes)))
    rng.shuffle(sequence)
    for k in sequence[:5]:
        _poll(end)
        r = routes[k]
        if len(r.s) > 55:
            continue
        positions = list(range(len(r.s)))
        rng.shuffle(positions)
        for i in positions[:7]:
            expelled = (r.s[i],)
            s = r.s[:i] + r.s[i + 1:]
            reduced = _Route(x, s)
            delta, pos = _insertion(x, reduced, block)
            if pos < 0:
                continue
            replacement = _insert_at(x, reduced, block, pos)
            if replacement is None:
                continue
            for j, dest in enumerate(routes):
                if j == k:
                    continue
                extra, place = _insertion(x, dest, expelled)
                if place < 0:
                    continue
                value = replacement.cost - r.cost + extra
                if value < best:
                    dest2 = _insert_at(x, dest, expelled, place)
                    if dest2 is not None:
                        best = value
                        result = (k, replacement, j, dest2)
    if result is None:
        return False
    k, r1, j, r2 = result
    routes[k], routes[j] = r1, r2
    return True


def _exact_repair(x, routes, pending, end):
    # Enumerate every insertion of the last few missing blocks, preserving
    # the order of the retained requests in each host route.
    if not pending or len(pending) > 3:
        return None
    if sum(len(r.s) + 1 for r in routes) > 45:
        return None
    best_cost = _INF
    best = None
    visits = 0

    def visit(current, depth, value):
        nonlocal best_cost, best, visits
        visits += 1
        if visits % 32 == 0:
            _poll(end)
        if depth == len(pending):
            if value < best_cost:
                best = tuple(current)
                best_cost = value
            return
        block = pending[depth]
        d, p = x.d[block[0]], x.p[block[-1]]
        # A rounded Euclidean insertion can save at most one unit per
        # added node. This routine deliberately uses no cost pruning.
        for k, r in enumerate(current):
            if r.D + d > x.cap or r.P + p > x.cap:
                continue
            for i in range(len(r.s) + 1):
                if r.left[i] < d or r.right[i] < p:
                    continue
                nr = _insert_at(x, r, block, i)
                if nr is None:
                    continue
                nxt = current[:]
                nxt[k] = nr
                visit(nxt, depth + 1, value + nr.cost - r.cost)
        nr = _route(x, block)
        if nr is not None:
            visit(current + [nr], depth + 1, value + nr.cost)

    try:
        visit(list(routes), 0, _total(routes))
    except _Expired:
        pass
    return best


def _repair(x, partial, removed, name, rng, end, tracker):
    routes = list(partial)
    blocks = _make_blocks(x, removed, rng, name)
    cache = {}
    missing = len(removed)
    regret = 3 if name == "regret3" else 2
    if name == "greedy":
        if rng.random() < 0.6:
            blocks.sort(key=lambda block: -sum(x.d[v] + x.p[v] for v in block))
    while blocks:
        _poll(end)
        if name == "exact" and len(blocks) <= 2:
            exact = _exact_repair(x, routes, blocks, min(end, _clock() + 0.012))
            if exact is not None:
                tracker[0] = (0, tuple(exact), ())
                return tuple(exact)
        if name == "greedy":
            which = 0
            choices = _placement_options(x, routes, blocks[0], cache, end)
        else:
            highest = -float("inf")
            choices = None
            which = 0
            for k, block in enumerate(blocks):
                if k % 8 == 0:
                    _poll(end)
                options = _placement_options(x, routes, block, cache, end)
                first = options[0][0]
                penalty = x.cost(block) + max(1, x.mat[0][x.loc[block[0]]])
                priority = sum((options[j][0] if j < len(options) else penalty)
                               - first for j in range(1, regret))
                priority += 0.05 * first + rng.random() * 0.1
                if priority > highest:
                    highest, choices, which = priority, options, k
        block = blocks.pop(which)
        option = choices[0]
        # Compare a paired insertion against two independent insertions.
        if len(block) == 2 and option[0] > 0 and rng.random() < 0.75:
            b1, b2 = (block[0],), (block[1],)
            o1 = _placement_options(x, routes, b1, cache, end)[0]
            temp = list(routes)
            if _put(x, temp, b1, o1):
                o2 = _placement_options(x, temp, b2, cache, end)[0]
                if o1[0] + o2[0] < option[0] and _put(x, temp, b2, o2):
                    routes = temp
                    missing -= 2
                    tracker[0] = (missing, tuple(routes), tuple(blocks))
                    continue
        ejected = False
        if name == "ejection" and option[0] > 2 and rng.random() < 0.45:
            ejected = _eject(x, routes, block, option, rng, end)
        if not ejected and not _put(x, routes, block, option):
            for v in block:
                single = _route(x, (v,))
                if single is None:
                    return None
                routes.append(single)
        missing -= len(block)
        tracker[0] = (missing, tuple(routes), tuple(blocks))
    return tuple(routes)


def _exact_order(x, r, end):
    # Held-Karp with known starting load. For a fixed visited subset the
    # cargo is independent of the order used to reach that subset.
    if len(r.s) <= 2 or len(r.s) > 8:
        return r
    key = tuple(sorted(r.s))
    old = x.exact_cache.get(key)
    if old is not None:
        return old if old.cost <= r.cost else r
    s = key
    size = len(s)
    full = (1 << size) - 1
    load = [r.D] * (full + 1)
    loc, mat, n = x.loc, x.mat, x.n
    dp = [{} for _ in range(full + 1)]
    dp[0][-1] = (0, -2)
    for mask in range(1, full + 1):
        bit = mask & -mask
        j = bit.bit_length() - 1
        load[mask] = load[mask ^ bit] + x.q[s[j]]
    for mask in range(full):
        if mask % 64 == 0:
            _poll(end)
        if not dp[mask]:
            continue
        unused = full ^ mask
        while unused:
            bit = unused & -unused
            unused ^= bit
            j = bit.bit_length() - 1
            new = mask | bit
            if load[new] > x.cap:
                continue
            b = s[j]
            best, parent = _INF, -2
            for i, (value, _) in dp[mask].items():
                a = s[i] if i >= 0 else 0
                if a > n and a - n == b:
                    continue
                v = value + mat[loc[a]][loc[b]]
                if v < best:
                    best, parent = v, i
            if parent != -2:
                dp[new][j] = (best, parent)
    if not dp[full]:
        return r
    last = min(dp[full], key=lambda i: dp[full][i][0] + mat[loc[s[i]]][0])
    mask = full
    order = []
    while last >= 0:
        order.append(s[last])
        parent = dp[mask][last][1]
        mask ^= 1 << last
        last = parent
    nr = _route(x, tuple(reversed(order)))
    if nr is None or nr.cost > r.cost:
        return r
    if len(x.exact_cache) < 16000:
        x.exact_cache[key] = nr
    return nr


def _intra(x, r, end, passes=3, exact=False):
    if len(r.s) < 2:
        return r
    if exact and len(r.s) <= 8:
        return _exact_order(x, r, end)
    original = r.s
    cached = x.intra_cache.get(original)
    if cached is not None:
        return cached
    mat = x.mat
    for _ in range(passes):
        _poll(end)
        s, a = r.s, r.a
        m = len(s)
        best = 0
        move = None
        # Symmetric 2-opt; the reversal is always capacity rechecked.
        for i in range(m - 1):
            if i % 16 == 0:
                _poll(end)
            far = min(m, i + (m if m <= 70 else 30))
            for j in range(i + 2, far + 1):
                delta = (mat[a[i]][a[j]] + mat[a[i + 1]][a[j + 1]]
                         - mat[a[i]][a[i + 1]] - mat[a[j]][a[j + 1]])
                if delta >= best:
                    continue
                cand = x.canonical(s[:i] + s[i:j][::-1] + s[j:])
                if x.feasible(cand):
                    best, move = delta, cand
        # Or-opt chains of length one to three.
        for i in range(m):
            if i % 16 == 0:
                _poll(end)
            for width in range(1, min(3, m - i) + 1):
                j = i + width
                removal = (mat[a[i]][a[j + 1]] - mat[a[i]][a[i + 1]]
                           - mat[a[j]][a[j + 1]])
                low = 0 if m <= 65 else max(0, i - 15)
                high = m if m <= 65 else min(m, j + 15)
                for k in range(low, high + 1):
                    if i <= k <= j:
                        continue
                    delta = (removal + mat[a[k]][a[i + 1]] + mat[a[j]][a[k + 1]]
                             - mat[a[k]][a[k + 1]])
                    if delta >= best:
                        continue
                    if k < i:
                        cand = s[:k] + s[i:j] + s[k:i] + s[j:]
                    else:
                        cand = s[:i] + s[j:k] + s[i:j] + s[k:]
                    cand = x.canonical(cand)
                    if x.feasible(cand):
                        best, move = delta, cand
        if move is None:
            break
        nr = _route(x, move)
        if nr is None or nr.cost >= r.cost:
            break
        r = nr
    if len(x.intra_cache) < 25000 and len(original) <= 150:
        x.intra_cache[original] = r
    return r


def _pair_move(x, A, B, end, extended=False):
    """Best improving move among two routes. Only touched routes are rebuilt."""
    if not A.s or not B.s:
        return None
    cache_key = (A.s, B.s, extended)
    if cache_key in x.pair_cache:
        return x.pair_cache[cache_key]
    mat = x.mat
    best = 0
    answer = None
    na, nb = len(A.s), len(B.s)
    if na * nb > 45000:
        return None

    def keep(sa, sb):
        nonlocal best, answer
        ra = _route(x, sa)
        if ra is None:
            return
        rb = _route(x, sb)
        if rb is None:
            return
        delta = ra.cost + rb.cost - A.cost - B.cost
        if delta < best:
            best, answer = delta, (ra, rb)

    for direction, (src, dest) in enumerate(((A, B), (B, A))):
        s, a = src.s, src.a
        m = len(s)
        for i in range(m):
            if i % 16 == 0:
                _poll(end)
            widths = (1, 2) if i + 1 < m and x.mate[s[i]] == s[i + 1] else (1,)
            for width in widths:
                j = i + width
                block = s[i:j]
                removal = (mat[a[i]][a[j + 1]] - mat[a[i]][a[i + 1]]
                           - mat[a[j]][a[j + 1]])
                if width == 2:
                    removal -= mat[a[i + 1]][a[j]]
                if m == width:
                    removal = -src.cost
                delta, pos = _insertion(x, dest, block, best - removal)
                if pos < 0 or removal + delta >= best:
                    continue
                one = s[:i] + s[j:]
                two = dest.s[:pos] + block + dest.s[pos:]
                if direction:
                    keep(two, one)
                else:
                    keep(one, two)

    # 2-opt* exchanges of tails. Prefix/suffix slack makes feasibility O(1).
    aa, ab = A.a, B.a
    for i in range(na + 1):
        if i % 16 == 0:
            _poll(end)
        for j in range(nb + 1):
            if (not i and not j) or (i == na and j == nb):
                continue
            delta = (mat[aa[i]][ab[j + 1]] + mat[ab[j]][aa[i + 1]]
                     - mat[aa[i]][aa[i + 1]] - mat[ab[j]][ab[j + 1]])
            if delta >= best or not _cut_feasible(A, i, B, j):
                continue
            keep(A.s[:i] + B.s[j:], B.s[:j] + A.s[i:])

    # Exchange individual requests and adjacent customer blocks.
    for i, v in enumerate(A.s):
        if i % 16 == 0:
            _poll(end)
        wa = (1, 2) if i + 1 < na and A.s[i + 1] == x.mate[v] else (1,)
        for j, w in enumerate(B.s):
            wb = (1, 2) if j + 1 < nb and B.s[j + 1] == x.mate[w] else (1,)
            for u in wa:
                ai = i + u
                da = A.pd[ai] - A.pd[i]
                pa = A.pp[ai] - A.pp[i]
                for z in wb:
                    bj = j + z
                    dd = B.pd[bj] - B.pd[j] - da
                    dp = B.pp[bj] - B.pp[j] - pa
                    if (dd > A.left[i] or dp > A.right[ai]
                            or -dd > B.left[j] or -dp > B.right[bj]):
                        continue
                    delta = (mat[aa[i]][ab[j + 1]] + mat[ab[bj]][aa[ai + 1]]
                             + mat[ab[j]][aa[i + 1]] + mat[aa[ai]][ab[bj + 1]]
                             - mat[aa[i]][aa[i + 1]] - mat[aa[ai]][aa[ai + 1]]
                             - mat[ab[j]][ab[j + 1]] - mat[ab[bj]][ab[bj + 1]])
                    if delta >= best:
                        continue
                    keep(A.s[:i] + B.s[j:bj] + A.s[ai:],
                         B.s[:j] + A.s[i:ai] + B.s[bj:])

    if extended and na * nb <= 90 and na + nb <= 22:
        # SWAP*: unlike a fixed-position swap, both requests are reinserted
        # at their cheapest capacity-feasible positions.
        reduced_a = [_Route(x, A.s[:i] + A.s[i + 1:]) for i in range(na)]
        reduced_b = [_Route(x, B.s[:j] + B.s[j + 1:]) for j in range(nb)]
        for i, v in enumerate(A.s):
            _poll(end)
            for j, w in enumerate(B.s):
                ra, rb = reduced_a[i], reduced_b[j]
                ca, ia = _insertion(x, ra, (w,))
                if ia < 0:
                    continue
                cb, ib = _insertion(x, rb, (v,))
                if ib < 0:
                    continue
                if ra.cost + rb.cost + ca + cb >= A.cost + B.cost + best:
                    continue
                keep(ra.s[:ia] + (w,) + ra.s[ia:],
                     rb.s[:ib] + (v,) + rb.s[ib:])

    if len(x.pair_cache) < 50000 and na + nb < 150:
        x.pair_cache[cache_key] = answer
    return answer


def _descent(x, routes, rng, end, full=False, extended=False):
    work = list(routes)
    if not work:
        return ()
    passes = ALNS_CONFIG["intra_passes"] if full else 2
    changed = set(range(len(work)))
    rounds = 7 if full else 2
    for round_no in range(rounds):
        _poll(end)
        for k in sorted(changed):
            if k < len(work) and work[k].s:
                work[k] = _intra(x, work[k], end, passes,
                                 exact=full and len(work[k].s) <= 7)
        if len(work) <= 1:
            break
        owner = {}
        for k, r in enumerate(work):
            for v in r.s:
                owner[v] = k
        pairs = []
        seen = set()
        for k in sorted(changed):
            if k >= len(work) or not work[k].s:
                continue
            r = work[k]
            nearby = []
            hit = set()
            if len(work) <= 8 or not x.near:
                nearby = [j for j in range(len(work)) if j != k and work[j].s]
            else:
                anchors = r.s if len(r.s) <= 18 else rng.sample(r.s, 18)
                for v in anchors:
                    physical = x.loc[v]
                    for u in (physical,) + x.near[physical][:12]:
                        for w in (u, u + x.n):
                            j = owner.get(w, -1)
                            if j >= 0 and j != k and j not in hit:
                                hit.add(j)
                                nearby.append(j)
                        if len(nearby) >= (12 if full else 5):
                            break
                    if len(nearby) >= (12 if full else 5):
                        break
            for j in nearby:
                pair = (min(k, j), max(k, j))
                if pair not in seen:
                    pairs.append(pair)
                    seen.add(pair)
        rng.shuffle(pairs)
        if not full:
            pairs = pairs[:ALNS_CONFIG["pair_scan"]]
        changed = set()
        for k, j in pairs:
            _poll(end)
            if not work[k].s or not work[j].s:
                continue
            move = _pair_move(x, work[k], work[j], end,
                              extended=extended and round_no == 0)
            if move is None:
                continue
            work[k], work[j] = move
            changed.add(k)
            changed.add(j)
        if not changed:
            break
    return tuple(r for r in work if r.s)


def _zero_shortcuts(x, routes, end, rng):
    # The checker requires zero nodes exactly once. Remove and reinsert
    # rather than discard them; the original position remains available.
    if not x.zeros or not routes:
        return tuple(routes)
    work = list(routes)
    zero_set = set(x.zeros)
    for _ in range(2):
        _poll(end)
        owner = {}
        for k, r in enumerate(work):
            for v in r.s:
                owner[v] = k
        zeros = [v for v in x.zeros if v in owner]
        rng.shuffle(zeros)
        changed = False
        for z in zeros:
            _poll(end)
            old_index = owner[z]
            old = work[old_index]
            pos = old.s.index(z)
            reduced = _Route(x, old.s[:pos] + old.s[pos + 1:])
            hosts = {old_index}
            if len(work) <= 40:
                hosts.update(range(len(work)))
            elif x.near:
                i = x.loc[z]
                for j in (i,) + x.near[i]:
                    for v in (j, x.n + j):
                        if v in owner:
                            hosts.add(owner[v])
            best = 0
            action = None
            for k in sorted(hosts):
                host = reduced if k == old_index else work[k]
                if not host.s and k != old_index:
                    continue
                delta, place = _insertion(x, host, (z,))
                if place < 0:
                    continue
                gain = reduced.cost - old.cost + delta
                if gain < best:
                    nr = _insert_at(x, host, (z,), place)
                    if nr is not None:
                        best, action = gain, (k, nr)
            if action is not None:
                k, nr = action
                work[old_index] = reduced
                work[k] = nr
                owner[z] = k
                changed = True
        if not changed:
            break
    return tuple(r for r in work if r.s)


def _tiny_partition(x, end):
    """Exact route enumeration and set partitioning for very small instances."""
    s = x.nodes
    m = len(s)
    if not m or m > 12:
        return None
    count = 1 << m
    D = [0] * count
    P = [0] * count
    for mask in range(1, count):
        bit = mask & -mask
        v = s[bit.bit_length() - 1]
        D[mask] = D[mask ^ bit] + x.d[v]
        P[mask] = P[mask ^ bit] + x.p[v]
    mat, loc = x.mat, x.loc
    calls = [0]

    @lru_cache(maxsize=260000)
    def path(mask, last, initial):
        calls[0] += 1
        if calls[0] % 512 == 0:
            _poll(end)
        if initial - D[mask] + P[mask] > x.cap:
            return _INF, -1
        v = s[last]
        rest = mask ^ (1 << last)
        if not rest:
            return mat[0][loc[v]], -1
        best, parent = _INF, -1
        bits = rest
        while bits:
            bit = bits & -bits
            bits ^= bit
            j = bit.bit_length() - 1
            u = s[j]
            if u > x.n and u - x.n == v:
                continue
            value = path(rest, j, initial)[0] + mat[loc[u]][loc[v]]
            if value < best:
                best, parent = value, j
        return best, parent

    costs = [_INF] * count
    ends = [-1] * count
    for mask in range(1, count):
        if mask % 64 == 0:
            _poll(end)
        if D[mask] > x.cap or P[mask] > x.cap:
            continue
        bits = mask
        while bits:
            bit = bits & -bits
            bits ^= bit
            j = bit.bit_length() - 1
            value = path(mask, j, D[mask])[0] + mat[loc[s[j]]][0]
            if value < costs[mask]:
                costs[mask], ends[mask] = value, j
    dp = [_INF] * count
    choose = [0] * count
    dp[0] = 0
    for mask in range(1, count):
        if mask % 64 == 0:
            _poll(end)
        first = mask & -mask
        rest = mask ^ first
        sub = rest
        while True:
            part = sub | first
            value = costs[part] + dp[mask ^ part]
            if value < dp[mask]:
                dp[mask], choose[mask] = value, part
            if not sub:
                break
            sub = (sub - 1) & rest
    routes = []
    mask = count - 1
    while mask:
        part = choose[mask]
        if not part:
            return None
        j = ends[part]
        remaining = part
        seq = []
        while j >= 0:
            seq.append(s[j])
            old = j
            j = path(remaining, j, D[part])[1]
            remaining ^= 1 << old
        routes.append(_Route(x, tuple(reversed(seq))))
        mask ^= part
    path.cache_clear()
    return tuple(routes)


def _pool_mix(x, saved, rng, end, max_seconds, seed):
    """Restricted set partitioning with every incumbent column protected."""
    if len(saved) < 2 or len(x.pool) < len(saved) + 10:
        return None
    _poll(end)
    if end - _clock() < 1.2:
        return None
    try:
        import highspy
        import numpy as np
    except Exception:
        return None
    _poll(end)
    if len(saved) > 110 or x.n > 350:
        root = rng.choice(saved)
        a = x.loc[rng.choice(root.s)]
        row = x.mat[a]
        ordered = sorted(range(len(saved)),
                         key=lambda k: min(row[x.loc[v]] for v in saved[k].s))
        chosen = []
        size = 0
        for k in ordered:
            if size + len(saved[k].s) > 380:
                continue
            chosen.append(k)
            size += len(saved[k].s)
            if len(chosen) >= 65 or size >= 350:
                break
        selected = set(chosen)
    else:
        selected = set(range(len(saved)))
    base = [r for k, r in enumerate(saved) if k in selected]
    untouched = [r for k, r in enumerate(saved) if k not in selected]
    if len(base) < 2:
        return None
    ids = sorted(v for r in base for v in r.s)
    index = {v: i for i, v in enumerate(ids)}
    columns = list(base)
    used = {tuple(sorted(r.s)) for r in base}
    extra = []
    for j, (key, r) in enumerate(x.pool.items()):
        if j % 512 == 0:
            _poll(end)
        if key not in used and all(v in index for v in key):
            extra.append(r)
    if not extra:
        return None
    if len(extra) > 9500:
        extra = rng.sample(extra, 9500)
    columns.extend(extra)
    starts = [0]
    entries = []
    costs = []
    for j, r in enumerate(columns):
        if j % 512 == 0:
            _poll(end)
        costs.append(float(r.cost))
        entries.extend(index[v] for v in r.s)
        starts.append(len(entries))
    if len(entries) > 320000:
        return None
    remaining = min(max_seconds, end - _clock() - 0.4)
    if remaining < 0.35:
        return None
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    h.setOptionValue("random_seed", int(seed) % 2147483647)
    h.setOptionValue("time_limit", remaining)
    h.setOptionValue("mip_rel_gap", 0.001)
    nr, nc = len(ids), len(columns)
    h.addRows(nr, np.ones(nr), np.ones(nr), 0,
              np.zeros(nr + 1, dtype=np.int32),
              np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64))
    h.addCols(nc, np.asarray(costs, dtype=np.float64),
              np.zeros(nc), np.ones(nc), len(entries),
              np.asarray(starts, dtype=np.int32),
              np.asarray(entries, dtype=np.int32),
              np.ones(len(entries)))
    h.changeColsIntegrality(nc, np.arange(nc, dtype=np.int32),
                            np.ones(nc, dtype=np.uint8))
    try:
        warm = np.zeros(nc)
        warm[:len(base)] = 1.0
        h.setSolution(nc, np.arange(nc, dtype=np.int32), warm)
    except Exception:
        pass
    remaining = min(remaining, end - _clock() - 0.35)
    if remaining < 0.25:
        return None
    h.setOptionValue("time_limit", remaining)
    h.run()
    solution = h.getSolution()
    if not solution.value_valid:
        return None
    result = untouched + [r for r, v in zip(columns, solution.col_value) if v > 0.5]
    return tuple(result)
# EVOLVE-BLOCK-END


def _owner_map(x, state):
    owner = [-1] * (2 * x.n + 1)
    for k, r in enumerate(state):
        for v in r.s:
            owner[v] = k
    return owner


def _replace_region(state, indices, repaired):
    removed = set(indices)
    return tuple(r for k, r in enumerate(state) if k not in removed) + tuple(repaired)


def _same_requests(old, new):
    original = [v for r in old for v in r.s]
    replacement = [v for r in new for v in r.s]
    if len(original) != len(replacement):
        return False
    return set(original) == set(replacement) and len(set(replacement)) == len(replacement)


def _stats_reset(cfg):
    ALNS_STATS.clear()
    ALNS_STATS.update({
        "operators": {
            name: {
                "attempted": 0,
                "accepted": 0,
                "repaired": 0,
                "improving": 0,
                "seconds": 0.0,
            } for name in cfg["weights"]
        },
        "first_feasible_s": None,
        "first_objective": None,
        "best_objective": None,
        "last_improvement_s": None,
        "moves": 0,
        "restarts": 0,
        "drift": 0,
    })


def solve(instance, time_limit_s, seed=0):
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    cfg = ALNS_CONFIG
    _stats_reset(cfg)
    rng = random.Random(seed)
    answer = None
    fallback_answer = None
    saved = ()
    best_cost = _INF
    current = ()
    current_cost = _INF
    best_partial = None
    x = None

    try:
        x = _Problem(instance)
        first = _initial(x)
        fallback_answer = _reconstruct(x, first)
        saved, answer, best_cost = _checkpoint(
            x, first, saved, answer, best_cost)
        if answer is None:
            alternative = _singletons(x)
            saved, answer, best_cost = _checkpoint(
                x, alternative, saved, answer, best_cost)
        if answer is None:
            # A quantity greater than capacity cannot be served indivisibly.
            # Preserve the complete per-customer best attempt in this case.
            return fallback_answer
        if not x.n:
            return answer
        current, current_cost = saved, best_cost
    except Exception:
        if answer is not None:
            return answer
        if fallback_answer is not None:
            return fallback_answer
        # Schema-valid input normally cannot reach this recovery branch.
        try:
            n = int(instance["num_customers"])
            customers = {int(c["id"]): c for c in instance["customers"]}
            routes = [[0, i, i + n, 0] for i in range(1, n + 1)]
            details = []
            value = 0
            for i, seq in enumerate(routes, 1):
                d = int(customers[i]["delivery_demand"])
                p = int(customers[i]["pickup_demand"])
                detail = []
                for v in seq:
                    role = "depot" if not v else ("linehaul" if v <= n else "backhaul")
                    detail.append({
                        "node_id": v, "role": role, "type": role,
                        "customer_id": i if v else 0,
                        "quantity": d if v == i else (p if v else 0),
                        "delivery": d if v == i else 0,
                        "pickup": p if v == n + i else 0,
                    })
                details.append(detail)
                mat = instance["distance_matrix"]
                value += mat[0][i] + mat[i][i] + mat[i][0]
            return {"objective_value": float(value), "routes": routes,
                    "routes_detailed": details}
        except Exception:
            return {"objective_value": 0.0, "routes": [], "routes_detailed": []}

    seed_end, descent_end, search_end = _phase_times(x, deadline, cfg)
    x.end = search_end
    x.pool_limit = cfg["pool_limit"]
    if _clock() >= search_end:
        return answer

    try:
        if 2 * x.n <= 12:
            exact = _tiny_partition(x, min(search_end, _clock() + 4.0))
            if exact is not None:
                saved, answer, best_cost = _checkpoint(
                    x, exact, saved, answer, best_cost)
                if _validate(x, answer) is not None:
                    return answer
    except Exception:
        pass

    try:
        _offer(x, saved)
        for candidate in _seeds(x, rng, seed_end):
            if _clock() >= seed_end:
                break
            if not candidate:
                continue
            _offer(x, candidate)
            if _total(candidate) < best_cost:
                saved, answer, best_cost = _checkpoint(
                    x, candidate, saved, answer, best_cost)
            if x.zeros and _clock() + 0.025 < seed_end:
                try:
                    improved = _zero_shortcuts(
                        x, candidate, min(seed_end, _clock() + 0.06), rng)
                    if _total(improved) < best_cost:
                        saved, answer, best_cost = _checkpoint(
                            x, improved, saved, answer, best_cost)
                except _Expired:
                    pass
    except Exception:
        pass

    if x.near is None and _clock() + 0.1 < descent_end:
        try:
            _make_neighbours(x, descent_end, _neighbour_count(x))
        except Exception:
            pass

    # Complete short descent transactions independently, so that a timeout
    # during a later transaction cannot discard earlier improvements.
    try:
        if _clock() < descent_end:
            first_polish = []
            for r in saved:
                if _clock() >= descent_end:
                    break
                first_polish.append(_intra(
                    x, r, descent_end, cfg["intra_passes"], exact=len(r.s) <= 7))
            if len(first_polish) == len(saved):
                trial = tuple(first_polish)
                _offer(x, trial)
                if _total(trial) < best_cost:
                    saved, answer, best_cost = _checkpoint(
                        x, trial, saved, answer, best_cost)
    except Exception:
        pass

    try:
        if _clock() < descent_end:
            trial = _descent(x, saved, rng, descent_end, full=True,
                             extended=x.n <= 450)
            _offer(x, trial)
            if _total(trial) < best_cost:
                saved, answer, best_cost = _checkpoint(
                    x, trial, saved, answer, best_cost)
    except Exception:
        pass

    current, current_cost = saved, best_cost
    try:
        owner = _owner_map(x, current)
        scale = max(1.0, sum(x.mat[0][i] for i in range(1, x.n + 1)) / x.n)
        weights = dict(cfg["weights"])
        rewards = {name: 0.0 for name in weights}
        counts = {name: 0 for name in weights}
        memory = {name: 1.0 for name in weights}
        search_start = _clock()
        next_pool = search_start + cfg["pool_period"]
        final_mix = False
        pool_enabled = 8 <= x.n <= 3500
        stagnant = 0
        failures = 0
        while _clock() < search_end:
            now = _clock()
            if (x.n <= 8 and stagnant >= cfg["max_stagnant_tiny"]
                    and ALNS_STATS["moves"] >= 1000):
                break
            if (pool_enabled and search_end - now > 1.6
                    and (now >= next_pool or
                         (not final_mix and search_end - now < 5.0))):
                next_pool = now + cfg["pool_period"]
                if search_end - now < 5.0:
                    final_mix = True
                try:
                    mix = _pool_mix(x, saved, rng, search_end,
                                    cfg["pool_seconds"], seed)
                    if mix is not None:
                        exact_value = _audit_state(x, mix)
                        if exact_value is not None and exact_value < best_cost:
                            old = best_cost
                            saved, answer, best_cost = _checkpoint(
                                x, mix, saved, answer, best_cost)
                            if best_cost < old:
                                current, current_cost = saved, best_cost
                                owner = _owner_map(x, current)
                                stagnant = 0
                except _Expired:
                    break
                except Exception:
                    pool_enabled = False
                continue

            if _restart_due(cfg, stagnant):
                current, current_cost = saved, best_cost
                owner = _owner_map(x, current)
                stagnant = 0
                ALNS_STATS["restarts"] += 1

            removal = _roulette(rng, _REMOVALS, weights, cfg)
            repair = _roulette(rng, _REPAIRS, weights, cfg)
            selected = (removal, repair)
            ops = ALNS_STATS["operators"]
            for name in selected:
                ops[name]["attempted"] += 1
                counts[name] += 1
            ALNS_STATS["moves"] += 1
            move_no = ALNS_STATS["moves"]
            q = _remove_count(x, cfg, rng, stagnant)
            complete = accepted = improved = new_record = False
            partial_tracker = [None]
            start_remove = _clock()
            repair_start = None
            try:
                ruined = _destroy(x, current, owner, removal, q, rng, cfg, search_end)
                repair_start = _clock()
                ops[removal]["seconds"] += repair_start - start_remove
                if ruined is None:
                    raise ValueError("No removable requests")
                indices, partial, missing = ruined
                old_region = tuple(current[k] for k in indices)
                partial_tracker[0] = (len(missing), partial, missing)
                best_partial = (indices, partial_tracker[0])
                rebuilt = _repair(x, partial, missing, repair, rng,
                                  search_end, partial_tracker)
                best_partial = (indices, partial_tracker[0])
                if rebuilt is None or not _same_requests(old_region, rebuilt):
                    raise ValueError("Incomplete repair")
                if any(r.peak > x.cap for r in rebuilt):
                    raise ValueError("Capacity failure")
                complete = True
                for name in selected:
                    ops[name]["repaired"] += 1
                _offer(x, rebuilt)
                if x.zeros and rng.random() < 0.4:
                    try:
                        rebuilt = _zero_shortcuts(
                            x, rebuilt, min(search_end, _clock() + 0.008), rng)
                    except _Expired:
                        _poll(search_end)
                pre_descent = rebuilt
                try:
                    local_budget = 0.045 if x.n <= 500 else 0.026
                    rebuilt = _descent(
                        x, rebuilt, rng, min(search_end, _clock() + local_budget),
                        full=False, extended=rng.random() < 0.12)
                except _Expired:
                    _poll(search_end)
                    rebuilt = pre_descent
                _offer(x, rebuilt)
                if not _same_requests(old_region, rebuilt):
                    raise ValueError("Invalid local exchange")
                measured = current_cost - _total(old_region) + _total(rebuilt)
                progress = min(1.0, max(0.0, (_clock() - search_start)
                                        / max(0.001, search_end - search_start)))
                improve_estimate = measured < current_cost
                if measured < best_cost or _accept(
                        rng, cfg, measured, current_cost, best_cost, scale, progress):
                    _poll(search_end)
                    trial = _replace_region(current, indices, rebuilt)
                    # Recompute rather than trust an apparent new record.
                    if measured < best_cost or move_no % 64 == 0:
                        true_value = _audit_state(x, trial)
                        if true_value is None:
                            raise ValueError("Global coverage failure")
                        if true_value != measured:
                            ALNS_STATS["drift"] += 1
                            trial = tuple(_Route(x, r.s) for r in trial)
                            measured = true_value
                            improve_estimate = measured < current_cost
                    if measured < best_cost:
                        before = best_cost
                        saved, answer, best_cost = _checkpoint(
                            x, trial, saved, answer, best_cost)
                        new_record = best_cost < before
                    accepted = True
                    improved = improve_estimate
                    current, current_cost = trial, measured
                    owner = _owner_map(x, current)
                    for name in selected:
                        ops[name]["accepted"] += 1
                        if improved:
                            ops[name]["improving"] += 1
                failures = 0
            except _Expired:
                if partial_tracker[0] is not None:
                    best_partial = ((), partial_tracker[0])
                if repair_start is None:
                    ops[removal]["seconds"] += _clock() - start_remove
                else:
                    ops[repair]["seconds"] += _clock() - repair_start
                break
            except Exception:
                failures += 1
                if repair_start is None:
                    ops[removal]["seconds"] += _clock() - start_remove
                # The failed transaction never modifies the incumbent.
                if failures >= 8:
                    current, current_cost = saved, best_cost
                    owner = _owner_map(x, current)
                if failures >= 25:
                    break
            if repair_start is not None:
                ops[repair]["seconds"] += _clock() - repair_start
            reward = _reward(new_record, improved, accepted, complete)
            for name in selected:
                rewards[name] += reward
            if new_record:
                stagnant = 0
            else:
                stagnant += 1
            if move_no % max(1, int(cfg["segment"])) == 0:
                _adapt(cfg, weights, rewards, counts, memory)

            # Fixed, non-evolvable audit interval. Rebuild derived state if
            # the estimated value or a cached summary ever becomes stale.
            if move_no % 64 == 0 and _clock() < search_end:
                checked = _audit_state(x, current)
                if checked is None:
                    ALNS_STATS["drift"] += 1
                    current, current_cost = saved, best_cost
                    owner = _owner_map(x, current)
                elif checked != current_cost:
                    ALNS_STATS["drift"] += 1
                    current = tuple(_Route(x, r.s) for r in current)
                    current_cost = checked
                    owner = _owner_map(x, current)
                if current_cost < best_cost:
                    saved, answer, best_cost = _checkpoint(
                        x, current, saved, answer, best_cost)
            if len(x.intra_cache) >= 25000:
                x.intra_cache.clear()
            if len(x.pair_cache) >= 50000:
                x.pair_cache.clear()
            if len(x.exact_cache) >= 16000:
                x.exact_cache.clear()
    except Exception:
        pass

    try:
        if _clock() < deadline - 0.12:
            checked = _audit_state(x, current)
            if checked is None or checked != current_cost:
                ALNS_STATS["drift"] += 1
                if checked is None:
                    current, current_cost = saved, best_cost
                else:
                    current = tuple(_Route(x, r.s) for r in current)
                    current_cost = checked
            if current_cost < best_cost:
                saved, answer, best_cost = _checkpoint(
                    x, current, saved, answer, best_cost)
    except Exception:
        pass

    try:
        if x.zeros and _clock() < deadline - 0.16:
            candidate = _zero_shortcuts(x, saved, deadline - 0.12, rng)
            if _total(candidate) < best_cost:
                saved, answer, best_cost = _checkpoint(
                    x, candidate, saved, answer, best_cost)
    except Exception:
        pass

    try:
        if _validate(x, answer) is not None:
            return answer
        candidate = _reconstruct(x, saved)
        if _validate(x, candidate) is not None:
            return candidate
        if _validate(x, fallback_answer) is not None:
            return fallback_answer
    except Exception:
        pass
    return answer if answer is not None else fallback_answer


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
