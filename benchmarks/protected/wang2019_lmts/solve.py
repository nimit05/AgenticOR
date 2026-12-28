def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
_START = time.monotonic()

import bisect
import heapq
import random
from collections import Counter, defaultdict

_clock = time.monotonic


class _Timeout(Exception):
    pass


def _check(end):
    if _clock() >= end:
        raise _Timeout()


class _Data:
    def __init__(self, instance, deadline, seed):
        self.end = deadline
        self.seed = int(seed) & 0x7fffffff
        self.rng = random.Random(seed)
        self.M = instance["fleet_size"]
        self.Q = instance["capacity"]
        self.L = instance["last_departure"]
        self.w = instance["wait_weight"]
        self.p = instance["ride_weight"]
        arrivals = instance["arrivals"]
        self.J = len(arrivals[0]["counts"]) if arrivals else 0
        a = [defaultdict(int) for _ in range(self.J)]
        self.H = 0
        for i, row in enumerate(arrivals):
            if i % 512 == 0:
                _check(deadline)
            t = row["time"]
            for j, q in enumerate(row["counts"]):
                if q:
                    a[j][t] += q
                    self.H += t * q
        self.coh = [sorted(z.items()) for z in a]
        self.times = [[t for t, q in z] for z in self.coh]
        self.D = [sum(q for t, q in z) for z in self.coh]
        self.N = sum(self.D)
        self.active = [j for j, q in enumerate(self.D) if q]
        self.events = sorted({t for z in self.coh for t, q in z})
        self.st = []
        self.rt = []
        self.d = []
        self.pos = []
        self.use = []
        self.by = [[] for _ in range(self.J)]
        self.arcs = 0
        for r, record in enumerate(instance["routes"]):
            if r % 1024 == 0:
                _check(deadline)
            stops = tuple(record["stops"])
            rides = tuple(record["ride_times"])
            self.st.append(stops)
            self.rt.append(rides)
            self.d.append(record["duration"])
            self.pos.append({j: k for k, j in enumerate(stops)})
            live = []
            for k, j in enumerate(stops):
                if 0 <= j < self.J and self.D[j]:
                    self.by[j].append(r)
                    live.append((j, k))
            self.use.append(tuple(live))
            self.arcs += len(live)
        self.R = len(self.st)
        self.routes = [r for r in range(self.R) if self.use[r]]
        self.minride = [0] * self.J
        self.mind = [0] * self.J
        for j in self.active:
            self.by[j].sort(key=lambda r: (
                self.d[r], self.rt[r][self.pos[r][j]], r))
            if self.by[j]:
                self.minride[j] = min(
                    self.rt[r][self.pos[r][j]] for r in self.by[j])
                self.mind[j] = self.d[self.by[j][0]]
        self.dm = min((self.d[r] for r in self.routes), default=1)
        self.lb = self.p * sum(self.D[j] * self.minride[j]
                               for j in self.active)
        self.best = None
        self.best_rows = None
        self.partial = None
        self.partial_rows = []
        self.partial_served = -1
        self.proven = False
        self.cp = None
        self.flow_class = None
        self.flow_time = 0.001
        self.feas_routes = None
        self.diagnostic = True
        self.tail = {}
        releases = Counter()
        for j in self.active:
            for a, q in self.coh[j]:
                releases[a] += q
        tail = 0
        for a in reversed(self.events):
            tail += releases[a]
            self.tail[a] = tail
            if tail > self.M * self.Q * (1 + (self.L - a) // self.dm):
                self.diagnostic = False


def _color(P, rows):
    """Recover vehicle IDs by coloring full, half-open route intervals."""
    heap = []
    used = 0
    trips = []
    for t, r, b in sorted(rows, key=lambda z: (z[0], z[1])):
        if heap and heap[0][0] <= t:
            _, v = heapq.heappop(heap)
        elif used < P.M:
            v = used
            used += 1
        else:
            return None
        heapq.heappush(heap, (t + P.d[r], v))
        trips.append({"vehicle": v, "departure": t, "route": r,
                      "board": list(b)})
    return trips


def _validate(P, trips, complete=True):
    """Independent sparse chronological replay of every hard constraint."""
    if not isinstance(trips, list):
        return None
    available = {}
    idx = [0] * P.J
    inventory = [0] * P.J
    last = [0] * P.J
    aboard = 0
    departure_sum = 0
    area = 0
    ride = 0
    for tr in sorted(trips, key=lambda x: x["departure"]):
        if not isinstance(tr, dict):
            return None
        t = tr["departure"]
        v = tr["vehicle"]
        r = tr["route"]
        b = tr["board"]
        if (type(t) is not int or not 0 <= t <= P.L or
                type(v) is not int or not 0 <= v < P.M or
                type(r) is not int or not 0 <= r < P.R):
            return None
        if t < available.get(v, 0):
            return None
        available[v] = t + P.d[r]
        if not isinstance(b, list) or len(b) != len(P.st[r]):
            return None
        if any(type(q) is not int or q < 0 for q in b):
            return None
        load = sum(b)
        if not 1 <= load <= P.Q:
            return None
        aboard += load
        departure_sum += t * load
        for j, c, q in zip(P.st[r], P.rt[r], b):
            if not q:
                continue
            if not 0 <= j < P.J:
                return None
            ride += c * q
            i = idx[j]
            z = P.coh[j]
            stock = inventory[j]
            prev = last[j]
            while i < len(z) and z[i][0] <= t:
                a, n = z[i]
                area += stock * (a - prev)
                stock += n
                prev = a
                i += 1
            area += stock * (t - prev)
            stock -= q
            if stock < 0:
                return None
            idx[j] = i
            inventory[j] = stock
            last[j] = t
    if complete and aboard != P.N:
        return None
    if aboard == P.N:
        for j in P.active:
            if inventory[j] or idx[j] != len(P.coh[j]):
                return None
        if area != departure_sum - P.H:
            return None
    # The departure-minus-release identity is used for the diagnostic
    # partial score too. Partial scores never compete with feasible scores.
    cost = P.w * (departure_sum - P.H) + P.p * ride
    return cost, aboard


def _keep(P, rows, partial=False):
    if rows is None:
        return False
    trips = _color(P, rows)
    if trips is None:
        return False
    result = _validate(P, trips, not partial)
    if result is None:
        return False
    cost, served = result
    if served != P.N:
        if partial and served > P.partial_served and served:
            P.partial_served = served
            P.partial = {"objective_value": cost, "trips": trips}
            P.partial_rows = [(z["departure"], z["route"], tuple(z["board"]))
                              for z in trips]
        return False
    if P.best is not None and cost >= P.best["objective_value"]:
        return False
    snapshot = [(z["departure"], z["route"], tuple(z["board"]))
                for z in trips]
    P.best = {"objective_value": cost, "trips": trips}
    P.best_rows = snapshot
    return True


def _split(P, t, r, g, loads):
    total = sum(loads)
    if not g <= total <= g * P.Q:
        return None
    left = list(loads)
    k = 0
    out = []
    for copies in range(g, 0, -1):
        amount = (total + copies - 1) // copies
        total -= amount
        b = [0] * len(left)
        while amount:
            while k < len(left) and not left[k]:
                k += 1
            if k >= len(left):
                return None
            q = min(amount, left[k])
            b[k] += q
            left[k] -= q
            amount -= q
        out.append((t, r, tuple(b)))
    return out


def _fifo(P, rows, details=False):
    """Assign explicit release cohorts to a chronological list of loads."""
    ptr = [0] * P.J
    rem = [z[0][1] if z else 0 for z in P.coh]
    ready = []
    assignments = [] if details else None
    for t, r, b in rows:
        amax = 0
        pieces = [] if details else None
        for j, k in P.use[r]:
            need = b[k]
            while need:
                i = ptr[j]
                if i >= len(P.coh[j]):
                    return None, None
                a = P.coh[j][i][0]
                if a > t:
                    return None, None
                q = min(rem[j], need)
                need -= q
                rem[j] -= q
                amax = max(amax, a)
                if details:
                    pieces.append((j, a, q))
                if not rem[j]:
                    ptr[j] += 1
                    if ptr[j] < len(P.coh[j]):
                        rem[j] = P.coh[j][ptr[j]][1]
        ready.append(amax)
        if details:
            assignments.append(pieces)
    return ready, assignments


def _fleet_ok(P, sched):
    heap = []
    for t, r in sched:
        if not 0 <= t <= P.L:
            return False
        while heap and heap[0] <= t:
            heapq.heappop(heap)
        if len(heap) >= P.M:
            return False
        heapq.heappush(heap, t + P.d[r])
    return True


def _flow(P, schedule, end, allow_missing=False):
    """
    Integral passenger network for fixed trips. Waiting nodes with no
    supply are contracted into boarding arcs. Group demand g implements
    one mandatory occupied seat on each of its g copies.
    """
    if not schedule or len(schedule) > P.N:
        return None
    if not allow_missing and len(schedule) * P.Q < P.N:
        return None
    if _clock() + max(0.015, 3 * P.flow_time) >= end:
        return None
    sched = sorted(schedule)
    if not _fleet_ok(P, sched):
        return None
    groups = Counter(sched)
    cells = sum(len(P.use[r]) for t, r in groups)
    cells += sum(len(P.coh[j]) for j in P.active)
    if cells > 400000 or _clock() + 0.000014 * cells >= end:
        return None
    if P.flow_class is None:
        from ortools.graph.python import min_cost_flow
        P.flow_class = min_cost_flow.SimpleMinCostFlow
    start = _clock()
    f = P.flow_class()
    add = f.add_arc_with_capacity_and_unit_cost
    supply = f.set_node_supply
    base = [0] * P.J
    node = 0
    for i, j in enumerate(P.active):
        if i % 1024 == 0:
            _check(end)
        base[j] = node
        prev = None
        for a, q in P.coh[j]:
            supply(node, q)
            if prev is not None:
                add(node - 1, node, P.D[j],
                    0 if allow_missing else P.w * (a - prev))
            prev = a
            node += 1
    sink = node + len(groups)
    supply(sink, -(P.N - len(sched)))
    discarded = []
    if allow_missing:
        # Exactly one unit of penalty for each unboarded passenger.
        # Thus a partial evaluation is a maximum-service flow.
        for j in P.active:
            discarded.append((j, add(base[j] + len(P.coh[j]) - 1,
                                     sink, P.D[j], 1)))
    refs = []
    for i, ((t, r), g) in enumerate(groups.items()):
        if i % 256 == 0:
            _check(end)
        u = node + i
        supply(u, -g)
        if P.Q > 1:
            add(u, sink, min(P.N, (P.Q - 1) * g), 0)
        edges = []
        possible = 0
        for j, k in P.use[r]:
            h = bisect.bisect_right(P.times[j], t) - 1
            if h < 0:
                continue
            cap = min(P.D[j], P.Q * g)
            cost = (0 if allow_missing else
                    P.p * P.rt[r][k] + P.w * (t - P.times[j][h]))
            edges.append((k, add(base[j] + h, u, cap, cost)))
            possible += cap
        if possible < g:
            return None
        refs.append((t, r, g, edges))
    if _clock() + max(0.012, 2.5 * P.flow_time, cells * 0.000006) >= end:
        return None
    status = f.solve()
    P.flow_time = max(0.0001, 0.7 * P.flow_time + 0.3 * (_clock() - start))
    if status != f.OPTIMAL:
        return None
    rows = []
    for t, r, g, edges in refs:
        b = [0] * len(P.st[r])
        for k, arc in edges:
            b[k] = int(f.flow(arc))
        new = _split(P, t, r, g, b)
        if new is None:
            return None
        rows.extend(new)
    if allow_missing:
        missing = {j: int(f.flow(arc)) for j, arc in discarded if f.flow(arc)}
        return sum(missing.values()), rows, missing
    return int(f.optimal_cost()), rows


def _row_cost(P, rows):
    return sum(P.w * t * sum(b) + P.p * sum(
        q * c for q, c in zip(b, P.rt[r]))
        for t, r, b in rows) - P.w * P.H


def _decode_buckets(P, solver, groups, slots):
    """Distribute aggregate loads among compatible duration/release slots."""
    bykey = defaultdict(list)
    for key, times in slots.items():
        bykey[key] = sorted(times, reverse=True)
    result = []
    for a, r, terminal, n, ys in groups:
        g = int(solver.value(n))
        if not g:
            continue
        b = [0] * len(P.st[r])
        for k, y in ys:
            b[k] = int(solver.value(y))
        split = _split(P, a, r, g, b)
        if split is None:
            return None
        key = (a, 0 if terminal else P.d[r])
        for _, _, board in split:
            if not bykey[key]:
                return None
            t = bykey[key].pop()
            if t < a:
                return None
            result.append((t, r, board))
    if any(z for z in bykey.values()):
        return None
    return sorted(result, key=lambda z: (z[0], z[1]))


# EVOLVE-BLOCK-START
_keep_base = _keep


def _keep(P, rows, partial=False):
    """Record every complete schedule's (departure, route) columns in a pool."""
    if not partial and rows:
        try:
            pool = getattr(P, "colpool", None)
            if pool is None:
                pool = set()
                P.colpool = pool
            if len(pool) < 20000:
                for t, r, b in rows:
                    pool.add((t, r))
        except Exception:
            pass
    return _keep_base(P, rows, partial)


def _catalogue(P, end, feasibility=False):
    """Remove routes dominated on duration, coverage and, when needed, rides."""
    name = "feas_routes" if feasibility else "quality_routes"
    cached = getattr(P, name, None)
    if cached is not None:
        return cached
    ordered = sorted(P.routes, key=lambda r: (
        P.d[r], -len(P.use[r]),
        sum(P.rt[r][k] for j, k in P.use[r]), r))
    containing = defaultdict(list)
    kept = []
    for i, r in enumerate(ordered):
        if i % 256 == 0:
            _check(end)
        entries = P.use[r]
        anchor = min(entries, key=lambda x: len(containing[x[0]]))[0]
        dominated = False
        for s in containing[anchor][:100]:
            if len(P.use[s]) < len(entries):
                continue
            pos = P.pos[s]
            if all(j in pos and (
                    feasibility or P.rt[s][pos[j]] <= P.rt[r][k])
                   for j, k in entries):
                dominated = True
                break
        if not dominated:
            kept.append(r)
            for j, k in entries:
                containing[j].append(r)
    result = sorted(kept)
    setattr(P, name, result)
    return result


def _prepare(P):
    if hasattr(P, "prefix"):
        return
    P.prefix = []
    P.moments = []
    for batches in P.coh:
        counts = [0]
        moments = [0]
        for a, q in batches:
            counts.append(counts[-1] + q)
            moments.append(moments[-1] + a * q)
        P.prefix.append(counts)
        P.moments.append(moments)
    P.scarcity = [1.0 / max(1, len(z)) for z in P.by]


def _candidates(P, j, limit, randomize):
    z = P.by[j]
    if len(z) <= limit:
        return z
    a = limit // 2
    if randomize:
        return z[:a] + P.rng.sample(z[a:], limit - a)
    step = max(1, (len(z) - a) // (limit - a))
    return z[:a] + z[a::step][:limit - a]


def _backward(P, mode, end):
    """Pack latest cohorts first, undoing blocked predecessor choices."""
    _prepare(P)
    rng = P.rng
    randomized = mode >= 5
    style = mode % 5
    remaining = P.D[:]
    latest = [-1] * P.J
    versions = [0] * P.J
    priority = []
    jitter = [rng.random() if randomized else 0 for j in range(P.J)]

    def update(j):
        versions[j] += 1
        n = remaining[j]
        if not n:
            latest[j] = -1
            return
        h = bisect.bisect_left(P.prefix[j], n)
        a = P.times[j][h - 1]
        latest[j] = a
        q = n - P.prefix[j][h - 1]
        if randomized:
            tie = (len(P.by[j]) * (.4 + jitter[j]), -q, -P.mind[j])
        elif style == 2:
            tie = (-P.mind[j], -q, len(P.by[j]))
        elif style == 3:
            tie = (-n, len(P.by[j]), -q)
        elif style == 4:
            tie = (n % P.Q, -P.mind[j], -q)
        else:
            tie = (len(P.by[j]), -P.mind[j], -q)
        heapq.heappush(priority, (-a, tie, j, versions[j]))

    for j in P.active:
        update(j)
    m = min(P.M, P.N)
    if not m:
        return [], P.N
    sentinel = P.L + max(P.d, default=0) + 1
    fleet = [(-sentinel, v) for v in range(m)]
    chains = [[] for v in range(m)]
    history = []
    banned = set()
    retries = 0
    left = P.N
    scans = 0
    while left:
        if len(history) % 16 == 0:
            _check(end)
        while priority and priority[0][3] != versions[priority[0][2]]:
            heapq.heappop(priority)
        if not priority:
            break
        j = priority[0][2]
        a = latest[j]
        neg, v = fleet[0]
        boundary = -neg
        terminal = boundary == sentinel
        best = None
        choice = None
        routes = _candidates(P, j, 128 if P.arcs < 30000 else 48,
                             randomized)
        for r in routes:
            scans += 1
            if scans % 512 == 0:
                _check(end)
            if r in banned:
                continue
            d = P.d[r]
            t = P.L if terminal else boundary - d
            if t < a:
                continue
            entries = [(z, k) for z, k in P.use[r] if remaining[z]]
            fill = min(P.Q, sum(remaining[z] for z, k in entries))
            ride = P.rt[r][P.pos[r][j]]
            if not randomized and style == 0:
                key = (d, -fill, ride, r)
            elif not randomized and style == 1:
                key = (-fill, d, ride, r)
            elif not randomized and style == 2:
                key = ((-fill, -d, ride, r) if terminal else
                       (d, -fill, ride, r))
            else:
                late = min(P.Q, sum(remaining[z] for z, k in entries
                                    if latest[z] == a))
                scarcity = sum(min(remaining[z], P.Q) * P.scarcity[z]
                               for z, k in entries)
                bonus = fill + .22 * late + .18 * min(fill, scarcity)
                factor = (.42, 1.1, .18, .78, .55)[style]
                penalty = 1 + factor * (d / P.dm - 1) * (
                    .08 if terminal else 1)
                penalty += .25 * P.p * (ride - P.minride[j]) / (
                    P.w * P.dm)
                if randomized:
                    bonus *= rng.uniform(.80, 1.20)
                key = (-bonus / penalty, -fill, d, ride, r)
            if best is None or key < best:
                best = key
                choice = (t, r)
        if choice is None:
            if not history or retries >= (5 if randomized else 2):
                break
            retries += 1
            count = min(len(history), rng.randint(1, 4) if randomized else 1)
            for _ in range(count):
                oldv, oldr, oldb, previous = history.pop()
                chains[oldv].pop()
                for z, k in P.use[oldr]:
                    if oldb[k]:
                        remaining[z] += oldb[k]
                        left += oldb[k]
                        update(z)
            banned = previous | {oldr}
            fleet = [(-(chain[-1][0] if chain else sentinel), vv)
                     for vv, chain in enumerate(chains)]
            heapq.heapify(fleet)
            continue
        t, r = choice
        b = [0] * len(P.st[r])
        queue = []
        for z, k in P.use[r]:
            if remaining[z]:
                extra = P.rt[r][k] - P.minride[z]
                tie = (extra if style == 4 else 0, -P.scarcity[z],
                       -remaining[z], jitter[z])
                heapq.heappush(queue, (-latest[z], z != j, tie, z, k))
        seats = P.Q
        while queue and seats:
            _, _, tie, z, k = heapq.heappop(queue)
            h = bisect.bisect_left(P.prefix[z], remaining[z])
            q = min(seats, remaining[z] - P.prefix[z][h - 1])
            b[k] += q
            seats -= q
            left -= q
            remaining[z] -= q
            update(z)
            if remaining[z] and seats:
                heapq.heappush(queue, (-latest[z], z != j, tie, z, k))
        b = tuple(b)
        chains[v].append((t, r, b, a))
        history.append((v, r, b, banned))
        banned = set()
        heapq.heapreplace(fleet, (-t, v))
        if len(priority) > 6 * (len(P.active) + 100):
            priority = [z for z in priority if versions[z[2]] == z[3]]
            heapq.heapify(priority)

    result = []
    for chain in chains:
        available = 0
        for latest_t, r, b, a in reversed(chain):
            t = max(a, available)
            if t > latest_t:
                return [], P.N
            result.append((t, r, b))
            available = t + P.d[r]
    return sorted(result, key=lambda x: (x[0], x[1])), left


def _compress(P, rows, end, passes=4, flow=True):
    """FIFO retiming, load-preserving route refinement, and integral reloading."""
    current = sorted(rows, key=lambda z: (z[0], z[1]))
    for iteration in range(passes):
        _check(end)
        ready, _ = _fifo(P, current)
        if ready is None:
            break
        heap = []
        unused = min(P.M, len(current))
        shifted = []
        for i, ((t, r, b), a) in enumerate(zip(current, ready)):
            if i % 256 == 0:
                _check(end)
            if unused:
                unused -= 1
                available = 0
            else:
                available = heapq.heappop(heap)
            nt = max(a, available)
            if nt > t:
                return current
            loaded = [(j, b[k]) for j, k in P.use[r] if b[k]]
            if loaded and len(loaded) <= 20:
                anchor = min(loaded, key=lambda z: len(P.by[z[0]]))[0]
                best = (sum(q * P.rt[r][P.pos[r][j]] for j, q in loaded),
                        P.d[r], r)
                for s in _candidates(P, anchor, 48, iteration > 0):
                    if P.d[s] > P.d[r] or s == r:
                        continue
                    pos = P.pos[s]
                    if all(j in pos for j, q in loaded):
                        key = (sum(q * P.rt[s][pos[j]] for j, q in loaded),
                               P.d[s], s)
                        if key < best:
                            best = key
                if best[2] != r:
                    r = best[2]
                    bb = [0] * len(P.st[r])
                    for j, q in loaded:
                        bb[P.pos[r][j]] = q
                    b = tuple(bb)
            heapq.heappush(heap, nt + P.d[r])
            shifted.append((nt, r, b))
        shifted.sort(key=lambda z: (z[0], z[1]))
        if shifted != current:
            _keep(P, shifted)
        if flow:
            val = _flow(P, [(t, r) for t, r, b in shifted], end)
            if val is not None:
                shifted = val[1]
                _keep(P, shifted)
        if shifted == current:
            break
        current = shifted
    return current


def _construct(P, end):
    _prepare(P)
    limit = min(end, _clock() + max(.8, min(3.2, .07 * (end - _clock()))))
    for mode in range(36):
        if _clock() >= limit:
            break
        try:
            rows, left = _backward(P, mode, limit)
            if left:
                if P.best is None and P.N - left > P.partial_served:
                    _keep(P, rows, True)
            else:
                _keep(P, rows)
                _compress(P, rows, limit, 2, False)
                if P.best["objective_value"] == P.lb:
                    return
        except Exception:
            pass
        if mode >= 8 and P.best is not None:
            break


def _forward(P, mode, end):
    """Dispatch by marginal benefit, penalizing loss of future fleet slots."""
    _prepare(P)
    rng = P.rng
    arrivals = sorted((a, j, n) for j in P.active for a, n in P.coh[j])
    counts = [0] * P.J
    served = [0] * P.J
    oldest = [0] * P.J
    pending = set()
    idx = 0
    fleet = [0] * min(P.M, P.N)
    rows = []
    left = P.N
    waiting = 0
    randomized = mode >= 4
    style = mode % 4
    duration_factor = (.65, 1.1, .25, .48)[style]
    ride_factor = (.8, .3, 1.4, .85)[style]
    if randomized:
        duration_factor *= rng.uniform(.5, 1.6)
        ride_factor *= rng.uniform(.5, 1.6)
    now = 0
    while left and fleet:
        if len(rows) % 16 == 0:
            _check(end)
        now = max(now, fleet[0])
        if not pending and idx < len(arrivals):
            now = max(now, arrivals[idx][0])
        if now > P.L:
            break
        while idx < len(arrivals) and arrivals[idx][0] <= now:
            a, j, n = arrivals[idx]
            if not counts[j]:
                oldest[j] = a
            counts[j] += n
            waiting += n
            pending.add(j)
            idx += 1
        if not pending:
            break
        if (style == 3 and idx < len(arrivals) and waiting < P.Q
                and arrivals[idx][0] - now <= max(1, P.dm // 4)):
            now = arrivals[idx][0]
            continue
        if P.arcs <= 1600:
            routes = P.routes
        else:
            anchors = heapq.nsmallest(8, pending, key=lambda j: (
                oldest[j], len(P.by[j]), -counts[j]))
            routes = sorted({r for j in anchors
                             for r in _candidates(P, j, 40, randomized)})
        future = left - waiting
        future_slots = None
        if future and len(fleet) <= 100:
            wave = arrivals[idx][0]
            future_slots = sum(1 + (P.L - max(u, wave)) // P.dm
                               for u in fleet[1:] if max(u, wave) <= P.L)
        best = None
        selected = None
        for ri, r in enumerate(routes):
            if ri % 256 == 255:
                _check(end)
            entries = [(P.w * oldest[j] + P.p * (
                P.rt[r][k] - P.minride[j]), -P.scarcity[j], j, k)
                for j, k in P.use[r] if counts[j]]
            if not entries:
                continue
            room = P.Q
            gain = 0.0
            excess = 0
            board = []
            for _, _, j, k in sorted(entries):
                q = min(room, counts[j])
                gain += q * (1 + .65 * (now - oldest[j]) / P.dm
                             + .15 * P.scarcity[j])
                excess += q * (P.rt[r][k] - P.minride[j])
                board.append((j, k, q))
                room -= q
                if not room:
                    break
            load = P.Q - room
            score = gain / (1 + duration_factor * (P.d[r] / P.dm - 1)
                            + ride_factor * P.p * excess /
                            (P.w * P.dm * load))
            if future_slots is not None:
                u = max(now + P.d[r], wave)
                own = 1 + (P.L - u) // P.dm if u <= P.L else 0
                if (future_slots + own) * P.Q < future:
                    score *= .001
            if randomized:
                score *= rng.uniform(.81, 1.19)
            key = (score, load, -excess, -P.d[r], -r)
            if best is None or key > best:
                best = key
                selected = (r, board)
        if selected is None:
            break
        r, board = selected
        b = [0] * len(P.st[r])
        for j, k, q in board:
            b[k] = q
            served[j] += q
            counts[j] -= q
            left -= q
            waiting -= q
            if counts[j]:
                h = bisect.bisect_right(P.prefix[j], served[j]) - 1
                oldest[j] = P.times[j][h]
            else:
                pending.discard(j)
        heapq.heapreplace(fleet, now + P.d[r])
        rows.append((now, r, tuple(b)))
    return rows, left


def _beam(P, end, width, variant):
    """
    Each state represents a complete prefix of a dispatch schedule.
    Future feasibility depends only on boarded counts and sorted
    vehicle availability, not on the particular prefix that produced it.
    """
    _prepare(P)
    active = P.active
    J = len(active)
    M = min(P.M, P.N)
    if not M or not J:
        return
    if J * M > 150000 or J > 600 or M > 500:
        return
    rng = P.rng
    local = {j: i for i, j in enumerate(active)}
    demand = tuple(P.D[j] for j in active)
    releases = [P.times[j] for j in active]
    prefix = [P.prefix[j] for j in active]
    moments = [P.moments[j] for j in active]
    routes = _catalogue(P, end)
    usable = set(routes)
    by = [[r for r in P.by[j] if r in usable] for j in active]
    entries = {
        r: [(local[j], k, P.p * (P.rt[r][k] - P.minride[j]))
            for j, k in P.use[r]]
        for r in routes}
    min_excess = P.best["objective_value"] - P.lb if P.best else 10 ** 30
    serial = 0
    initial = (0, (0,) * J, (P.events[0],) * M, None, P.N)
    frontier = [initial]
    best_partial = P.partial_served
    duration_bias = (.18, .52, .9, .03)[variant % 4]
    hold_depth = 2 if variant % 3 == 1 else 1
    route_limit = max(8, min(45, 1600 // max(1, width)))
    depths = 0

    def moment(i, n):
        h = bisect.bisect_right(prefix[i], n) - 1
        if h == len(releases[i]):
            return moments[i][-1]
        return moments[i][h] + (n - prefix[i][h]) * releases[i][h]

    def unpack(path):
        rows = []
        while path is not None:
            path, t, r, board = path
            b = [0] * len(P.st[r])
            for i, k, q in board:
                b[k] = q
            rows.append((t, r, tuple(b)))
        rows.reverse()
        return rows

    while frontier:
        _check(end)
        depths += 1
        candidates = {}
        for state_idx, (cost, done, fleet, path, left) in enumerate(frontier):
            if state_idx % 4 == 0:
                _check(end)
            if cost >= min_excess:
                continue
            earliest = fleet[0]
            if earliest > P.L:
                continue
            first = [None] * J
            next_a = P.L + 1
            for i in range(J):
                if done[i] < demand[i]:
                    h = bisect.bisect_right(prefix[i], done[i]) - 1
                    first[i] = releases[i][h]
                    next_a = min(next_a, first[i])
            t0 = max(earliest, next_a)
            if t0 > P.L:
                continue
            starts = [t0]
            h = bisect.bisect_right(P.events, t0)
            if h < len(P.events):
                starts.extend(P.events[h:h + hold_depth])
            for t in starts:
                if t > P.L:
                    continue
                stock = [0] * J
                pending = []
                for i in range(J):
                    if first[i] is None or first[i] > t:
                        continue
                    h = bisect.bisect_right(releases[i], t)
                    stock[i] = prefix[i][h] - done[i]
                    pending.append(i)
                if not pending:
                    continue
                pending.sort(key=lambda i: (
                    first[i], len(by[i]), -stock[i], i))
                if len(routes) <= 2 * route_limit:
                    pool = routes
                else:
                    poolset = set()
                    anchors = pending[:6]
                    if len(pending) > 6:
                        anchors += rng.sample(pending[6:], min(3, len(pending) - 6))
                    for i in anchors:
                        rr = by[i]
                        if len(rr) <= route_limit:
                            poolset.update(rr)
                        else:
                            poolset.update(rr[:route_limit // 2])
                            poolset.update(rng.sample(
                                rr[route_limit // 2:], route_limit // 2))
                    pool = sorted(poolset)
                ranked = []
                for ri, r in enumerate(pool):
                    if ri % 128 == 127:
                        _check(end)
                    avail = [(i, k, ex) for i, k, ex in entries[r]
                             if stock[i]]
                    if not avail:
                        continue
                    loaded = min(P.Q, sum(stock[i] for i, k, ex in avail))
                    urgency = max(t - first[i] for i, k, ex in avail)
                    cheap = min(ex for i, k, ex in avail)
                    bias = (loaded * (1 + .35 * urgency / P.dm)
                            / (1 + duration_bias * (P.d[r] / P.dm - 1)
                               + cheap / (P.w * P.dm)))
                    ranked.append((-bias, r, avail))
                if len(ranked) > route_limit:
                    ranked = heapq.nsmallest(route_limit, ranked)
                for _, r, avail in ranked:
                    ret = t + P.d[r]
                    ff = [max(t, u) for u in fleet[1:]]
                    bisect.insort(ff, ret)
                    ff = tuple(ff)
                    future_cap = sum(1 + (P.L - u) // P.dm
                                     for u in ff if u <= P.L) * P.Q
                    if future_cap + P.Q < left:
                        continue
                    orders = [sorted(avail, key=lambda z: (
                        P.w * first[z[0]] + z[2],
                        len(by[z[0]]), -stock[z[0]], z[0]))]
                    if len(avail) > 1 and sum(stock[i] for i, k, ex in avail) > P.Q:
                        orders.append(sorted(avail, key=lambda z: (
                            len(by[z[0]]), first[z[0]], z[2], z[0])))
                        if variant % 2:
                            orders.append(sorted(avail, key=lambda z: (
                                z[2], -stock[z[0]], first[z[0]])))
                    boards = set()
                    for order in orders:
                        room = P.Q
                        board = []
                        for i, k, ex in order:
                            q = min(stock[i], room)
                            board.append((i, k, q))
                            room -= q
                            if not room:
                                break
                        signature = tuple(sorted(board))
                        if signature in boards:
                            continue
                        boards.add(signature)
                        load = P.Q - room
                        remaining = left - load
                        if remaining > future_cap:
                            continue
                        new = list(done)
                        newcost = cost
                        for i, k, q in board:
                            j = active[i]
                            released_sum = moment(i, done[i] + q) - moment(i, done[i])
                            newcost += P.w * (t * q - released_sum)
                            newcost += q * P.p * (P.rt[r][k] - P.minride[j])
                            new[i] += q
                        if newcost >= min_excess:
                            continue
                        new = tuple(new)
                        newpath = (path, t, r, signature)
                        if not remaining:
                            rows = unpack(newpath)
                            if _keep(P, rows):
                                min_excess = P.best["objective_value"] - P.lb
                                if not min_excess:
                                    return
                            continue
                        if ff[0] > P.L:
                            continue
                        key = (new, ff)
                        old = candidates.get(key)
                        if old is not None and old[1] <= newcost:
                            continue
                        ready = ff[0]
                        unavoidable = 0
                        waiting = 0
                        pressure = 0.0
                        for i in range(J):
                            if new[i] == demand[i]:
                                continue
                            h = bisect.bisect_right(releases[i], ready)
                            q = prefix[i][h] - new[i]
                            if q > 0:
                                waiting += q
                                unavoidable += ready * q - (
                                    moments[i][h] - moment(i, new[i]))
                                pressure += q / max(1, len(by[i]))
                        bound = newcost + P.w * unavoidable
                        if bound >= min_excess:
                            continue
                        if waiting > P.Q:
                            slots = list(ff)
                            q = waiting
                            extra = 0
                            for _ in range(min(64, (q + P.Q - 1) // P.Q)):
                                u = slots[0]
                                take = min(P.Q, q)
                                extra += take * (u - ready)
                                q -= take
                                heapq.heapreplace(slots, u + P.dm)
                                if not q:
                                    break
                            bound += P.w * extra
                            if bound >= min_excess:
                                continue
                        workload = sum(min(P.dm * 3, u - ready) for u in ff)
                        score = (bound + P.w * (
                            .12 * P.dm * pressure
                            + duration_bias * workload *
                            min(P.Q, remaining / max(1, M))
                            + .09 * P.dm * remaining))
                        if variant >= 3:
                            score *= rng.uniform(.98, 1.02)
                        serial += 1
                        candidates[key] = (score, newcost, serial, newpath,
                                           remaining)
                if len(candidates) > max(5000, width * 100):
                    small = heapq.nsmallest(
                        width * 8, candidates.items(),
                        key=lambda x: (x[1][0], x[1][1], x[1][2]))
                    candidates = dict(small)
        if not candidates:
            break
        ranked = heapq.nsmallest(
            width * 4, candidates.items(),
            key=lambda x: (x[1][0], x[1][1], x[1][2]))
        frontier = []
        pareto = defaultdict(list)
        for (done, fleet), (score, cost, serial_id, path, left) in ranked:
            previous = pareto[done]
            if any(c <= cost and all(a <= b for a, b in zip(f, fleet))
                   for c, f in previous):
                continue
            previous.append((cost, fleet))
            frontier.append((cost, done, fleet, path, left))
            if P.best is None and P.N - left > best_partial:
                best_partial = P.N - left
                if depths % 4 == 0 or left <= P.Q * M:
                    _keep(P, unpack(path), True)
            if len(frontier) >= width:
                break


def _cp_module(P):
    if P.cp is None:
        from ortools.sat.python import cp_model
        P.cp = cp_model
    return P.cp


def _solver(P, cp, seconds, end, feasibility=False, variant=0):
    seconds = min(seconds, end - _clock() - .35)
    if seconds < .05:
        return None
    solver = cp.CpSolver()
    p = solver.parameters
    p.num_workers = 2
    p.max_time_in_seconds = seconds
    p.random_seed = (P.seed + 7919 * variant) & 0x7fffffff
    p.log_search_progress = False
    p.symmetry_level = 1
    if feasibility:
        p.stop_after_first_solution = True
        p.linearization_level = 2
    return solver


def _bucket_rescue(P, end, seconds, variant=0):
    """Reverse-time job assignment with nested release workload limits."""
    cp = _cp_module(P)
    routes = _catalogue(P, end, True)
    M = min(P.M, P.N)
    Q = P.Q
    if not routes or not M:
        return False
    events = P.events
    cells = sum(1 + len(P.use[r]) for r in routes)
    exact = True
    if len(events) * cells > 150000:
        step = max(1, (len(events) * cells + 109999) // 110000)
        events = [events[min(i + step - 1, len(events) - 1)]
                  for i in range(0, len(events), step)]
        exact = False
    if len(events) * cells > 240000:
        return False
    durations = sorted({P.d[r] for r in routes})
    pairs = sum(bisect.bisect_right(durations, P.L - a) for a in events)
    if pairs * M > 190000:
        return False
    release = defaultdict(Counter)
    for j in P.active:
        for a, q in P.coh[j]:
            release[events[bisect.bisect_left(events, a)]][j] += q
    model = cp.CpModel()
    var = model.new_int_var
    add = model.add
    alln = []
    groups = []
    terminal = []
    byduration = defaultdict(list)
    inv = {j: 0 for j in P.active}
    cumul = Counter()
    hn = Counter()
    hy = Counter()
    if P.partial_rows:
        colored = _color(P, P.partial_rows)
        ready, _ = _fifo(P, P.partial_rows)
        if colored and ready is not None:
            last = {tr["vehicle"]: i for i, tr in enumerate(colored)}
            allowed = set(routes)
            for i, tr in enumerate(colored):
                r = tr["route"]
                if r not in allowed:
                    continue
                term = last[tr["vehicle"]] == i
                a = events[-1] if term else events[
                    bisect.bisect_left(events, ready[i])]
                hn[a, r, term] += 1
                for j, k in P.use[r]:
                    hy[a, r, term, k] += tr["board"][k]
    for ii, a in enumerate(events):
        _check(end)
        cumul.update(release[a])
        boarding = defaultdict(list)
        for ri, r in enumerate(routes):
            if ri % 512 == 0:
                _check(end)
            entries = [(j, k) for j, k in P.use[r] if cumul[j]]
            if not entries:
                continue
            kinds = []
            if a + P.d[r] <= P.L:
                kinds.append(False)
            if a == events[-1]:
                kinds.append(True)
            for term in kinds:
                upper = min(sum(cumul[j] for j, k in entries),
                            M if term else M * ((P.L - a) // P.d[r]))
                n = var(0, upper, "")
                ys = []
                for j, k in entries:
                    cap = min(cumul[j], Q * upper)
                    y = var(0, cap, "")
                    boarding[j].append(y)
                    ys.append((k, y))
                    if hy[a, r, term, k]:
                        model.add_hint(y, min(cap, hy[a, r, term, k]))
                load = sum(y for k, y in ys)
                add(load >= n)
                add(load <= Q * n)
                if hn[a, r, term]:
                    model.add_hint(n, min(upper, hn[a, r, term]))
                if term:
                    terminal.append(n)
                else:
                    byduration[a, P.d[r]].append(n)
                groups.append((a, r, term, n, ys))
                alln.append(n)
        for j in P.active:
            if not cumul[j]:
                continue
            nxt = 0 if ii + 1 == len(events) else var(0, cumul[j], "")
            add(nxt + sum(boarding[j]) == inv[j] + release[a][j])
            inv[j] = nxt
    if not terminal:
        return False
    add(sum(terminal) <= M)
    add(sum(alln) >= (P.N + Q - 1) // Q)
    add(sum(alln) <= min(P.N, M * (1 + (P.L - events[0]) // P.dm)))
    jobs = []
    work = [0] * M
    byevent = defaultdict(list)
    for (a, d), counts in byduration.items():
        byevent[a].append((d, counts))
    for a in reversed(events):
        _check(end)
        terms = [[] for v in range(M)]
        for d, counts in byevent[a]:
            xs = []
            for v in range(M):
                x = var(0, (P.L - a) // d, "")
                terms[v].append(d * x)
                jobs.append((a, d, v, x))
                xs.append(x)
            add(sum(xs) == sum(counts))
        for v in range(M):
            if terms[v]:
                nxt = var(0, P.L - a, "")
                add(nxt == work[v] + sum(terms[v]))
                work[v] = nxt
    if variant % 2 == 0:
        for v in range(1, M):
            add(work[v - 1] >= work[v])
    model.minimize(sum(alln))
    solver = _solver(P, cp, seconds, end, True, variant)
    if solver is None:
        return False
    status = solver.solve(model)
    if status == cp.INFEASIBLE and exact:
        P.proven = True
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return False
    chains = [[] for v in range(M)]
    for a, d, v, x in jobs:
        q = int(solver.value(x))
        if q:
            chains[v].extend([(a, d)] * q)
    slots = defaultdict(list)
    for chain in chains:
        boundary = P.L
        for a, d in sorted(chain, reverse=True):
            boundary -= d
            if boundary < a:
                return False
            slots[a, d].append(boundary)
    slots[events[-1], 0] = [P.L] * sum(
        int(solver.value(n)) for n in terminal)
    rows = _decode_buckets(P, solver, groups, slots)
    if rows is not None:
        _keep(P, rows)
    return P.best is not None


def _grid(P, seeds, routes, upper, limit, end):
    seeds = sorted({t for t in seeds if 0 <= t <= upper})
    if not seeds:
        return [], False
    durations = sorted({P.d[r] for r in routes})
    seen = set(seeds)
    heap = seeds[:]
    heapq.heapify(heap)
    scans = 0
    while heap:
        t = heapq.heappop(heap)
        for d in durations:
            scans += 1
            if scans % 4096 == 0:
                _check(end)
            u = t + d
            if u > upper:
                break
            if u not in seen:
                if len(seen) >= limit:
                    seen = set(seeds)
                    wave = seeds
                    for depth in range(4):
                        nxt = []
                        for dd in durations:
                            for a in wave:
                                u = a + dd
                                if len(seen) >= limit:
                                    return sorted(seen), False
                                if u <= upper and u not in seen:
                                    seen.add(u)
                                    nxt.append(u)
                        if not nxt:
                            break
                        wave = nxt
                    return sorted(seen), False
                seen.add(u)
                heapq.heappush(heap, u)
    return sorted(seen), True


def _repair(P, end, seconds, removed=None, variant=0, budget=70000,
            columns=None):
    """
    Release-compressed passenger network. A departure connects directly
    to the most recent release node of each destination. Waiting between
    releases is charged on carry arcs, and remaining wait on boarding arcs.
    """
    if _clock() + .40 >= end:
        return False, False
    cp = _cp_module(P)
    optimize = P.best is not None
    frozen = []
    hint = []
    if removed is None:
        pool = {j: P.coh[j] for j in P.active}
        hint = P.best_rows if optimize else P.partial_rows
    else:
        if not P.best_rows:
            return False, False
        ready, pieces = _fifo(P, P.best_rows, True)
        if ready is None:
            return False, False
        tmp = defaultdict(Counter)
        for i, row in enumerate(P.best_rows):
            if i in removed:
                hint.append(row)
                for j, a, q in pieces[i]:
                    tmp[j][a] += q
            else:
                frozen.append(row)
        pool = {j: sorted(z.items()) for j, z in tmp.items()}
    if not pool:
        return False, False
    dests = sorted(pool)
    total = {j: sum(q for a, q in pool[j]) for j in dests}
    N = sum(total.values())
    if N * (P.L * P.w + max(P.d, default=0) * P.p + 1) >= 2 ** 60:
        return False, False
    if columns is not None:
        routes = {r for t, r in columns}
        routes.update(r for t, r, b in hint)
    else:
        allowed = set(_catalogue(P, end, not optimize))
        routes = {r for j in dests for r in P.by[j] if r in allowed}
        routes.update(r for t, r, b in hint)
    routes = sorted(routes)
    if not routes:
        return False, False
    live = {r: [(j, k) for j, k in P.use[r] if j in pool]
            for r in routes}
    times = {j: [a for a, q in pool[j]] for j in dests}
    prefix = {}
    for j in dests:
        z = []
        count = 0
        for a, q in pool[j]:
            count += q
            z.append(count)
        prefix[j] = z
    seeds = {a for j in dests for a in times[j]}
    lower = min(seeds)
    upper = P.L
    seeds.update(t for t, r, b in hint)
    if removed is not None:
        upper = min(P.L, max(t for t, r, b in hint) +
                    max(P.d[r] for t, r, b in hint))
        seeds.update(t + P.d[r] for t, r, b in frozen
                     if lower <= t + P.d[r] <= upper)
    if not optimize:
        seeds.add(P.L)
    exact = True
    cells = sum(1 + len(live[r]) for r in routes)
    if columns is None and cells * len(seeds) > budget:
        selected = {r for t, r, b in hint}
        for j in dests:
            choices = [r for r in P.by[j] if r in live]
            if not choices:
                return False, False
            selected.add(choices[0])
            selected.add(min(choices, key=lambda r: (
                P.rt[r][P.pos[r][j]], P.d[r])))
            selected.add(min(choices, key=lambda r: (
                P.d[r] / max(1, len(live[r])), -len(live[r]))))
            if variant and len(choices) > 3:
                selected.add(P.rng.choice(choices))
        routes = sorted(selected)
        cells = sum(1 + len(live[r]) for r in routes)
        exact = False
    bytime = None
    if columns is not None:
        bytime = defaultdict(list)
        for t, r in sorted(set(columns) | {(t, r) for t, r, b in hint}):
            if 0 <= t <= P.L and r in live and live[r]:
                bytime[t].append(r)
        grid = sorted(bytime)
        exact = False
        if not grid:
            return False, False
    else:
        grid, full = _grid(P, seeds, routes, upper,
                           max(len(seeds), budget // max(1, cells)), end)
        exact = exact and full and removed is None
        if not grid or len(grid) * cells > max(2 * budget, 180000):
            return False, False

    model = cp.CpModel()
    var = model.new_int_var
    add = model.add
    hn = Counter((t, r) for t, r, b in hint)
    hy = Counter()
    for t, r, b in hint:
        for j, k in live[r]:
            if b[k]:
                hy[t, r, k] += b[k]
    boarding = defaultdict(list)
    hinted_boarding = Counter()
    objective = []
    starts = defaultdict(list)
    returns = defaultdict(list)
    variables = []
    alln = []
    M = min(P.M, N)
    cutoff = None
    if optimize:
        cutoff = (sum(P.w * t * sum(b) + P.p * sum(
            q * c for q, c in zip(b, P.rt[r])) for t, r, b in hint)
                  - P.w * sum(a * q for j in dests for a, q in pool[j])
                  - P.p * sum(total[j] * P.minride[j] for j in dests))
        if cutoff <= 0:
            return False, exact
    count = 0
    for t in grid:
        _check(end)
        for r in (routes if bytime is None else bytime[t]):
            count += 1
            if count % 512 == 0:
                _check(end)
            entries = []
            maxpass = 0
            for j, k in live[r]:
                h = bisect.bisect_right(times[j], t) - 1
                if h < 0:
                    continue
                coeff = (P.w * (t - times[j][h])
                         + P.p * (P.rt[r][k] - P.minride[j]))
                if optimize and coeff > cutoff and not hy[t, r, k]:
                    continue
                entries.append((j, k, h, coeff))
                maxpass += prefix[j][h]
            if not entries:
                continue
            upper_n = min(M, maxpass)
            n = var(0, upper_n, "")
            ys = []
            for j, k, h, coeff in entries:
                cap = min(prefix[j][h], P.Q * upper_n)
                if optimize and coeff:
                    cap = min(cap, cutoff // coeff)
                y = var(0, cap, "")
                ys.append((k, y))
                boarding[j, h].append(y)
                if optimize and coeff:
                    objective.append(coeff * y)
                q = hy[t, r, k]
                hinted_boarding[j, h] += q
                if optimize or q:
                    model.add_hint(y, min(q, cap))
            load = sum(y for k, y in ys)
            if P.Q == 1:
                add(load == n)
            else:
                add(load <= P.Q * n)
                add(load >= n)
            if optimize or hn[t, r]:
                model.add_hint(n, min(upper_n, hn[t, r]))
            starts[t].append(n)
            returns[t + P.d[r]].append(n)
            variables.append((t, r, n, ys))
            alln.append(n)
    if not variables:
        return False, False
    for j in dests:
        inv = 0
        hint_inv = 0
        for h, (a, q) in enumerate(pool[j]):
            if h + 1 < len(pool[j]):
                gap = times[j][h + 1] - a
                cap = prefix[j][h]
                if optimize:
                    cap = min(cap, cutoff // (P.w * gap))
                nxt = var(0, cap, "")
                if optimize:
                    objective.append(P.w * gap * nxt)
                    hint_inv += q - hinted_boarding[j, h]
                    model.add_hint(nxt, max(0, min(cap, hint_inv)))
            else:
                nxt = 0
            add(nxt + sum(boarding[j, h]) == inv + q)
            inv = nxt
    add(sum(alln) >= (N + P.Q - 1) // P.Q)
    fixed_delta = Counter()
    for t, r, b in frozen:
        fixed_delta[t] += 1
        fixed_delta[t + P.d[r]] -= 1
    fixed = 0
    busy = 0
    hint_busy = 0
    hint_delta = Counter()
    for t, r, b in hint:
        hint_delta[t] += 1
        hint_delta[t + P.d[r]] -= 1
    for ii, t in enumerate(sorted(set(starts) | set(returns) |
                                  set(fixed_delta))):
        if ii % 512 == 0:
            _check(end)
        fixed += fixed_delta[t]
        hint_busy += hint_delta[t]
        if t > upper and not frozen:
            break
        cap = min(M, P.M - fixed)
        if cap < 0:
            return False, False
        nxt = var(0, cap, "")
        add(nxt == busy + sum(starts[t]) - sum(returns[t]))
        if optimize:
            model.add_hint(nxt, max(0, min(cap, hint_busy)))
        busy = nxt
    if optimize:
        expr = sum(objective)
        add(expr <= cutoff)
        model.minimize(expr)
    else:
        model.minimize(sum(alln))
    solver = _solver(P, cp, seconds, end, not optimize, variant)
    if solver is None:
        return False, False
    if optimize and len(variables) < 9000:
        solver.parameters.linearization_level = 2
    status = solver.solve(model)
    if status == cp.INFEASIBLE and exact and not optimize:
        P.proven = True
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return False, False
    rows = list(frozen)
    for i, (t, r, n, ys) in enumerate(variables):
        if i % 4096 == 0:
            _check(end)
        g = int(solver.value(n))
        if not g:
            continue
        b = [0] * len(P.st[r])
        for k, y in ys:
            b[k] = int(solver.value(y))
        part = _split(P, t, r, g, b)
        if part is None:
            return False, False
        rows.extend(part)
    improved = _keep(P, rows)
    if _clock() + .1 < end:
        try:
            previous = P.best["objective_value"] if P.best else None
            _compress(P, rows, min(end, _clock() + .65), 2, True)
            if P.best and (previous is None or
                           P.best["objective_value"] < previous):
                improved = True
        except Exception:
            pass
    return improved, bool(exact and optimize and status == cp.OPTIMAL)


def _pool_columns(P, end, limit=45000):
    """Pool of seen route-time columns, plus local time/route perturbations."""
    if not P.best_rows:
        return None
    rng = P.rng
    ev = P.events

    def size(c):
        return 1 + len(P.use[c[1]])

    base = {(t, r) for t, r, b in P.best_rows}
    cols = set(base)
    total = sum(size(c) for c in cols)
    pool = list(getattr(P, "colpool", set()) - cols)
    rng.shuffle(pool)
    extras = []
    for i, (t, r, b) in enumerate(P.best_rows):
        if i % 256 == 0:
            _check(end)
        h = bisect.bisect_left(ev, t)
        near = {t - 1, t + 1}
        if h > 0:
            near.add(ev[h - 1])
        if h < len(ev):
            near.add(ev[h])
        if h + 1 < len(ev):
            near.add(ev[h + 1])
        for u in near:
            if 0 <= u <= P.L and u != t:
                extras.append((u, r))
        loaded = [j for j, k in P.use[r] if b[k]]
        if loaded:
            anchor = min(loaded, key=lambda j: len(P.by[j]))
            for s in _candidates(P, anchor, 12, True)[:5]:
                if s != r:
                    extras.append((t, s))
    rng.shuffle(extras)
    merged = []
    for a, b in zip(pool, extras):
        merged.append(a)
        merged.append(b)
    merged.extend(pool[len(extras):])
    merged.extend(extras[len(pool):])
    for c in merged:
        if c in cols:
            continue
        s = size(c)
        if total + s > limit:
            continue
        cols.add(c)
        total += s
    return list(cols)


def _pool_solve(P, end, seconds, variant):
    if not P.best_rows or _clock() + .8 >= end:
        return False
    cols = _pool_columns(P, end)
    if not cols:
        return False
    improved, _ = _repair(P, end, seconds, variant=variant, columns=cols)
    return improved


def _push(P, schedule):
    heap = []
    unused = min(P.M, len(schedule))
    out = []
    for t, r in sorted(schedule):
        if unused:
            unused -= 1
        else:
            t = max(t, heapq.heappop(heap))
        if t > P.L:
            return None
        heapq.heappush(heap, t + P.d[r])
        out.append((t, r))
    return sorted(out)


def _residual(P, end):
    """Recover missing passengers by maximum-service flow and route exchanges."""
    if not P.partial_rows:
        return
    trips = _color(P, P.partial_rows)
    if not trips:
        return
    boundary = {}
    schedule = []
    for tr in reversed(trips):
        v, r = tr["vehicle"], tr["route"]
        t = P.L if v not in boundary else boundary[v] - P.d[r]
        boundary[v] = t
        schedule.append((t, r))
    schedule.sort()
    val = _flow(P, schedule, end, True)
    if not val:
        return
    missing, rows, residual = val
    _keep(P, rows, True)
    for iteration in range(8):
        if not missing or P.best:
            return
        _check(end)
        proposals = []
        indices = list(range(len(rows)))
        if len(indices) > 120:
            indices = P.rng.sample(indices, 100) + indices[-20:]
        for j in sorted(residual, key=lambda j: (
                -P.times[j][-1], len(P.by[j]), -residual[j]))[:12]:
            choices = _candidates(P, j, 32, True)
            for s in choices[:5]:
                for t in {P.times[j][0], P.times[j][-1], P.L}:
                    proposals.append((-P.Q, -1, t, s))
            for i in indices:
                t, r, b = rows[i]
                if t < P.times[j][0]:
                    continue
                load = sum(b)
                for s in choices:
                    if s == r:
                        continue
                    retained = sum(b[k] for z, k in P.use[r]
                                   if z in P.pos[s])
                    gain = min(residual[j], P.Q - retained) - (load - retained)
                    if gain < -1:
                        continue
                    proposals.append((-gain + .04 * (P.d[s] - P.d[r])
                                      + .05 * P.rng.random(), i, t, s))
                    if len(proposals) >= 6000:
                        break
                if len(proposals) >= 6000:
                    break
            if len(proposals) >= 6000:
                break
        proposals.sort()
        if len(proposals) > 160:
            proposals = proposals[:100] + P.rng.sample(proposals[100:], 60)
        best = None
        for score, i, t, s in proposals:
            if _clock() + max(.025, 3 * P.flow_time) >= end:
                return
            trial = schedule[:]
            if i >= 0:
                trial[i] = (t, s)
            else:
                trial.append((t, s))
            trial = _push(P, trial)
            if trial is None or trial == schedule:
                continue
            val = _flow(P, trial, end, True)
            if not val:
                continue
            m, rr, miss = val
            if m < missing:
                _keep(P, rr, True)
                best = (m, rr, miss)
                break
            if m == missing and best is None:
                if sum(P.d[r] for t, r in trial) < sum(
                        P.d[r] for t, r in schedule):
                    best = (m, rr, miss)
        if best is None:
            return
        missing, rows, residual = best
        schedule = [(t, r) for t, r, b in rows]


def _rescue(P, end):
    if P.partial_rows:
        try:
            _residual(P, min(end, _clock() + 1.3))
        except Exception:
            pass
    trial = 0
    while P.best is None and not P.proven and _clock() + .5 < end:
        trial += 1
        left = end - _clock()
        try:
            if trial % 3 != 2:
                _bucket_rescue(P, end, left * (.47 if trial == 1 else .65),
                               trial - 1)
            else:
                _repair(P, end, left * .55, variant=trial, budget=110000)
        except Exception:
            pass
        if P.best or P.proven:
            return
        limit = min(end, _clock() + min(1.6, .14 * (end - _clock())))
        for k in range(40):
            if _clock() >= limit or P.best:
                break
            try:
                if k % 6 == 0:
                    rows, left = _forward(P, 4 + trial + k, limit)
                else:
                    rows, left = _backward(P, 5 + 41 * trial + k, limit)
                if not left or P.N - left > P.partial_served:
                    _keep(P, rows, bool(left))
            except Exception:
                pass
        if not P.best and _clock() + .2 < end:
            try:
                _residual(P, min(end, _clock() + .75))
            except Exception:
                pass


def _exchange(P, end, rounds=3):
    """Explore coordinated route/return-time changes with global flow scoring."""
    if not P.best_rows:
        return
    rng = P.rng
    for iteration in range(rounds):
        _check(end)
        rows = P.best_rows
        ready, pieces = _fifo(P, rows, True)
        if ready is None:
            return
        schedule = [(t, r) for t, r, b in rows]
        n = len(rows)
        events = sorted(set(P.events) |
                        {t + P.d[r] for t, r in schedule if t + P.d[r] <= P.L})
        scores = []
        for i, (t, r, b) in enumerate(rows):
            loss = sum(q * (P.w * (t - a) + P.p * (
                P.rt[r][P.pos[r][j]] - P.minride[j]))
                       for j, a, q in pieces[i])
            scores.append((-(loss + 1) * rng.uniform(.45, 1.55), i))
        order = [i for z, i in heapq.nsmallest(min(n, 180), scores)]
        seen = set()
        improved = False
        for i in order:
            if _clock() + max(.035, 3 * P.flow_time) >= end:
                return
            t, r, b = rows[i]
            loaded = [j for j, k in P.use[r] if b[k]]
            if not loaded:
                continue
            anchor = min(loaded, key=lambda j: len(P.by[j]))
            choices = _candidates(P, anchor, 45, True)
            alternatives = []
            for s in choices:
                if s == r:
                    continue
                pos = P.pos[s]
                lost = sum(b[P.pos[r][j]] for j in loaded if j not in pos)
                delta = sum(b[P.pos[r][j]] * (
                    P.rt[s][pos[j]] - P.rt[r][P.pos[r][j]])
                            for j in loaded if j in pos)
                alternatives.append((P.p * delta + P.w * (
                    .45 * (P.d[s] - P.d[r]) + lost * P.dm), s))
            alternatives.sort()
            moves = []
            h = bisect.bisect_left(events, t)
            times = {ready[i], max(0, t - 1)}
            times.update(events[max(0, h - 2):h + 2])
            for a in times:
                if a != t and a <= P.L:
                    moves.append(((a - t) * sum(b), (i,), ((a, r),)))
            for delta, s in alternatives[:5]:
                moves.append((delta, (i,), ((t, s),)))
                if ready[i] < t:
                    moves.append((delta - P.w * (t - ready[i]) * sum(b),
                                  (i,), ((ready[i], s),)))
            if (n - 1) * P.Q >= P.N:
                moves.append((sum(b), (i,), ()))
            if n < P.N:
                for j, a, q in sorted(pieces[i], key=lambda z: z[1])[:3]:
                    rr = _candidates(P, j, 35, False)
                    if not rr:
                        continue
                    s = min(rr, key=lambda z: (
                        P.rt[z][P.pos[z][j]], P.d[z]))
                    for z in {s, rr[0]}:
                        gain = q * (P.w * (t - a) + P.p * (
                            P.rt[r][P.pos[r][j]] - P.rt[z][P.pos[z][j]]))
                        moves.append((-gain, (), ((a, z),)))
            near = list(range(max(0, i - 5), min(n, i + 6)))
            rng.shuffle(near)
            for h in near[:6]:
                if i == h:
                    continue
                u, s, c = rows[h]
                if r != s and t != u:
                    moves.append((.1, (i, h), ((t, s), (u, r))))
                destinations = set(loaded)
                destinations.update(j for j, k in P.use[s] if c[k])
                if sum(b) + sum(c) <= P.Q:
                    j = min(destinations, key=lambda z: len(P.by[z]))
                    for z in _candidates(P, j, 36, False):
                        if all(x in P.pos[z] for x in destinations):
                            a = max(ready[i], ready[h])
                            moves.append((P.w * ((a - t) * sum(b) +
                                                  (a - u) * sum(c)),
                                          (i, h), ((a, z),)))
                            break
                if alternatives:
                    for delta, z in alternatives[:2]:
                        if P.d[z] >= P.d[r]:
                            continue
                        a = max(ready[h], min(u, t + P.d[z]))
                        moves.append((delta + P.w * (a - u) * sum(c),
                                      (i, h), ((t, z), (a, s))))
            rng.shuffle(moves)
            moves.sort(key=lambda z: z[0])
            if len(moves) > 16:
                moves = moves[:11] + rng.sample(moves[11:], 5)
            for score, deleted, inserted in moves:
                if _clock() + max(.025, 3 * P.flow_time) >= end:
                    return
                key = (tuple(schedule[h] for h in deleted), inserted)
                if key in seen:
                    continue
                seen.add(key)
                trial = [z for h, z in enumerate(schedule) if h not in deleted]
                trial.extend(inserted)
                trial.sort()
                if not _fleet_ok(P, trial):
                    trial = _push(P, trial)
                if trial is None or trial == schedule:
                    continue
                val = _flow(P, trial, end)
                if val is None:
                    continue
                cost, candidate = val
                if cost < P.best["objective_value"] and _keep(P, candidate):
                    improved = True
                    _compress(P, candidate, end, 2, True)
                    break
            if improved:
                break
        if not improved:
            return


def _neighborhood(P, iteration):
    """Destroy linked trips by shared cohorts, fleet succession or congestion."""
    rows = P.best_rows
    n = len(rows)
    if n < 2:
        return None
    rng = P.rng
    ready, pieces = _fifo(P, rows, True)
    if ready is None:
        return None
    sample = rng.sample(range(n), min(n, 100))
    loss = {}
    for i in sample:
        t, r, b = rows[i]
        loss[i] = sum(q * (P.w * (t - a) +
                           P.p * (P.rt[r][P.pos[r][j]] - P.minride[j]))
                      for j, a, q in pieces[i])
    if iteration % 4:
        center = max(sample, key=lambda i: (loss[i] + 1) * rng.uniform(.4, 1.6))
    else:
        center = rng.choice(sample)
    size = min(n, rng.randint(6, 18))
    style = iteration % 5
    if style == 0:
        a = max(0, min(n - size, center - rng.randrange(size)))
        return set(range(a, a + size))
    selected = {center}
    cohorts = {(j, a) for j, a, q in pieces[center]}
    stops = {j for j, a in cohorts}
    t0, r0, b0 = rows[center]
    if style == 1:
        colored = _color(P, rows)
        if colored:
            vehicle = colored[center]["vehicle"]
            same = [i for i, z in enumerate(colored)
                    if z["vehicle"] == vehicle]
            same.sort(key=lambda i: abs(i - center))
            selected.update(same[:max(2, size // 2)])
    indices = range(max(0, center - 5 * size),
                    min(n, center + 5 * size + 1))
    ranks = []
    for i in indices:
        if i in selected:
            continue
        t, r, b = rows[i]
        shared = sum(q for j, a, q in pieces[i] if (j, a) in cohorts)
        common = sum(q for j, a, q in pieces[i] if j in stops)
        overlap = max(0, min(t + P.d[r], t0 + P.d[r0]) - max(t, t0))
        adjacency = min(abs(t + P.d[r] - t0), abs(t0 + P.d[r0] - t))
        slack = P.Q - sum(b)
        if style == 2:
            rank = 5 * shared + 2 * common - .15 * abs(t - t0)
        elif style == 3:
            rank = 2 * overlap + common + .3 * slack - .25 * abs(t - t0)
        else:
            rank = common + shared + 3 * P.dm / (1 + adjacency) - .12 * abs(t - t0)
        ranks.append((-rank + rng.random(), i))
    for _, i in sorted(ranks):
        selected.add(i)
        if len(selected) >= size:
            break
    return selected


def _window_destroy(P, op, size):
    """Departure-window destroy: trips nearest in departure time to a
    loss-weighted center (op 0), or destination-related trips within a
    wider time window (op 1)."""
    rows = P.best_rows
    n = len(rows)
    if n < 2:
        return None
    rng = P.rng
    ready, pieces = _fifo(P, rows, True)
    if ready is None:
        return None
    sample = rng.sample(range(n), min(n, 120))
    best = None
    center = sample[0]
    for i in sample:
        t, r, b = rows[i]
        loss = sum(q * (P.w * (t - a) +
                        P.p * (P.rt[r][P.pos[r][j]] - P.minride[j]))
                   for j, a, q in pieces[i])
        key = (loss + 1) * rng.uniform(.3, 1.7)
        if best is None or key > best:
            best = key
            center = i
    S = max(2, min(n, size))
    t0 = rows[center][0]
    if op == 0:
        shift = rng.uniform(-.5, .5) * P.dm
        ranked = sorted(range(n), key=lambda i: (
            abs(rows[i][0] - t0 - shift) + .5 * rng.random()))
        return set(ranked[:S])
    stops = {j for j, a, q in pieces[center]}
    lo = max(0, center - 3 * S)
    hi = min(n, center + 3 * S + 1)
    ranks = []
    for i in range(lo, hi):
        if i == center:
            continue
        t, r, b = rows[i]
        common = sum(q for j, a, q in pieces[i] if j in stops)
        rank = P.dm * (2 * common + (1 if common else 0)) - abs(t - t0)
        ranks.append((-rank - rng.random() * P.dm, i))
    ranks.sort()
    return {center} | {i for _, i in ranks[:S - 1]}


def _alns(P, end):
    """Adaptive departure-window ALNS with CP-SAT sub-repair until deadline."""
    rng = P.rng
    nops = 6
    weights = [1.0] * nops
    size = 12
    seen = set()
    stale = 0
    global_done = False
    iteration = 0
    while _clock() + .55 < end and P.best["objective_value"] > P.lb:
        iteration += 1
        previous = P.best["objective_value"]
        total = sum(weights)
        x = rng.random() * total
        op = 0
        for k, wgt in enumerate(weights):
            x -= wgt
            if x <= 0:
                op = k
                break
        try:
            if op < 2:
                removed = _window_destroy(P, op, size + rng.randint(-2, 2))
            else:
                removed = _neighborhood(P, 5 * iteration + (op - 1))
            if removed and len(removed) >= 2:
                key = (previous, frozenset(removed))
                if key not in seen:
                    seen.add(key)
                    if len(seen) > 20000:
                        seen.clear()
                    seconds = min(.45 + .09 * len(removed), 3.0,
                                  end - _clock() - .4)
                    if seconds > .1:
                        start = _clock()
                        _repair(P, end, seconds, removed, iteration,
                                min(60000, 12000 + 2500 * len(removed)))
                        used = _clock() - start
                        if op < 2:
                            if used < .5 * seconds:
                                size = min(40, size + 1)
                            elif used >= .95 * seconds:
                                size = max(4, size - 2)
        except Exception:
            pass
        gain = P.best["objective_value"] < previous
        reward = 5.0 if gain else 0.0
        weights[op] = max(.15, .85 * weights[op] + .15 * (reward + .3))
        if gain:
            stale = 0
            try:
                _exchange(P, min(end, _clock() + .6), 3)
            except Exception:
                pass
            continue
        stale += 1
        if stale % 6 == 3 and _clock() + 1.5 < end:
            try:
                _pool_solve(P, end, min(4, .2 * (end - _clock())),
                            iteration + 211)
            except Exception:
                pass
        if stale % 8 == 0 and _clock() + .8 < end:
            try:
                _exchange(P, min(end, _clock() + .85), 6)
            except Exception:
                pass
        if stale % 20 == 0 and _clock() + 1.0 < end:
            try:
                limit = min(end, _clock() + 1.5)
                if len(P.active) <= 80 and min(P.M, P.N) <= 50:
                    _beam(P, limit, 24 + 8 * (iteration % 4), iteration + 3)
                else:
                    rows, left = _forward(P, 5 + iteration, limit)
                    if not left:
                        _keep(P, rows)
                        _compress(P, rows, limit, 3, True)
            except Exception:
                pass
        if stale >= 40 and not global_done and _clock() + 2.0 < end:
            global_done = True
            try:
                _, proven = _repair(P, end, min(6, end - _clock() - .45),
                                    variant=iteration + 101, budget=65000)
                if proven:
                    return
            except Exception:
                pass


def _improve(P, end):
    if not P.best_rows or P.best["objective_value"] == P.lb:
        return
    try:
        _compress(P, P.best_rows, min(end, _clock() + 1.5), 5, True)
    except Exception:
        pass
    if P.best["objective_value"] == P.lb:
        return
    for mode in range(8):
        if _clock() + .5 >= end:
            return
        try:
            limit = min(end, _clock() + .24)
            rows, left = _forward(P, mode, limit)
            if not left:
                _keep(P, rows)
                _compress(P, rows, limit, 2, True)
        except Exception:
            pass
    if P.best["objective_value"] == P.lb:
        return
    estimated = (P.arcs + len(P.routes)) * (P.L - P.events[0] + 1)
    try:
        limit = min(end, _clock() + min(3.3, .10 * (end - _clock())))
        _exchange(P, limit, 20)
    except Exception:
        pass
    if P.best["objective_value"] == P.lb or _clock() + .5 >= end:
        return
    if len(P.active) <= 100 and min(P.M, P.N) <= 80:
        for k, width in enumerate((16, 40)):
            if _clock() + .6 >= end:
                break
            try:
                limit = min(end, _clock() + min(2.5, .07 * (end - _clock())))
                _beam(P, limit, width, k)
            except Exception:
                pass
    if P.best["objective_value"] == P.lb or _clock() + .5 >= end:
        return
    try:
        remaining = end - _clock()
        allowance = min(28, remaining * (
            .76 if estimated <= 35000 else .50 if estimated <= 150000 else .31))
        if allowance > .5:
            _, proven = _repair(P, end, allowance, budget=95000)
            if proven:
                return
    except Exception:
        pass
    if P.best["objective_value"] != P.lb and _clock() + .8 < end:
        try:
            _pool_solve(P, end, min(8, .25 * (end - _clock())), 7)
        except Exception:
            pass
    try:
        _alns(P, end)
    except Exception:
        pass


def _run(P):
    if not P.N:
        _keep(P, [])
        return
    reserve = min(3.0, .32 + .000017 * (
        len(P.events) + len(P.active) + (P.N + P.Q - 1) // P.Q))
    end = P.end - reserve
    try:
        _construct(P, end)
    except Exception:
        pass
    if P.best is None and _clock() + .15 < end:
        limit = min(end, _clock() + min(1.8, .06 * (end - _clock())))
        for mode in range(6):
            if _clock() >= limit or P.best:
                break
            try:
                rows, left = _forward(P, mode, limit)
                if not left or P.N - left > P.partial_served:
                    _keep(P, rows, bool(left))
            except Exception:
                pass
    if (P.best is None and _clock() + .3 < end and
            len(P.active) <= 80 and min(P.M, P.N) <= 60):
        try:
            _beam(P, min(end, _clock() + 1.2), 12, 1)
        except Exception:
            pass
    if P.best is None and _clock() < end:
        try:
            _rescue(P, end)
        except Exception:
            pass
    if P.best is not None and _clock() + .1 < end:
        try:
            _improve(P, end)
        except Exception:
            pass
# EVOLVE-BLOCK-END


def solve(instance: dict, time_limit_s: int, seed=0) -> dict:
    deadline = _START + max(0.5 * time_limit_s, 0.9 * time_limit_s - 1.0)
    P = None
    try:
        P = _Data(instance, deadline, seed)
        _run(P)
    except Exception:
        pass
    if P is not None:
        if P.best is not None:
            saved = P.best
            try:
                checked = _validate(P, saved["trips"], True)
                if checked is not None:
                    return {"objective_value": checked[0],
                            "trips": saved["trips"]}
            except Exception:
                pass
            return saved
        if P.partial is not None and not P.proven:
            try:
                checked = _validate(P, P.partial["trips"], False)
                if checked is not None:
                    return {"objective_value": checked[0],
                            "trips": P.partial["trips"]}
            except Exception:
                pass
        if P.N and not P.proven and P.M:
            try:
                for j in P.active:
                    if P.by[j]:
                        r = P.by[j][0]
                        b = [0] * len(P.st[r])
                        b[P.pos[r][j]] = min(P.Q, P.D[j])
                        trips = _color(P, [(P.L, r, tuple(b))])
                        checked = _validate(P, trips, False)
                        if checked is not None:
                            return {"objective_value": checked[0],
                                    "trips": trips}
            except Exception:
                pass
    return {"objective_value": 0, "trips": []}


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
