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
def _backward(P, mode, end, quick=False):
    """Latest-release anchor; predecessor jobs use full route duration."""
    rng = P.rng
    rem = P.D[:]
    ptr = [len(z) - 1 for z in P.coh]
    top = [z[-1][1] if z else 0 for z in P.coh]
    latest = [z[-1][0] if z else -1 for z in P.coh]
    version = [0] * P.J
    order = []
    random_tie = mode >= 5

    def put(j):
        if not rem[j]:
            return
        if random_tie:
            tie = rng.random()
        elif mode == 2:
            tie = -P.mind[j]
        elif mode == 3:
            tie = -rem[j]
        elif mode == 4:
            tie = rem[j] % P.Q
        else:
            tie = len(P.by[j])
        heapq.heappush(order, (-latest[j], tie, -P.mind[j], j, version[j]))

    for j in P.active:
        put(j)
    boundaries = []
    unused = min(P.M, P.N)
    result = []
    left = P.N
    scans = 0
    while left and order:
        if len(result) % 64 == 0:
            _check(end)
        while order:
            _, _, _, anchor, ver = heapq.heappop(order)
            if rem[anchor] and version[anchor] == ver:
                break
        else:
            break
        if not unused and (not boundaries or quick):
            break
        boundary = None if unused else -boundaries[0]
        choices = P.by[anchor]
        if not choices:
            break
        if len(choices) > 160 and random_tie:
            choices = choices[:32] + rng.sample(choices[32:], 112)
        best = None
        chosen = None
        saturated = boundary is not None
        for r in choices:
            scans += 1
            if scans % 2048 == 0:
                _check(end)
            dur = P.d[r]
            t = P.L if boundary is None else boundary - dur
            if t < latest[anchor]:
                if not random_tie:
                    break
                continue
            fill = min(P.Q, sum(rem[j] for j, k in P.use[r]))
            ride = P.rt[r][P.pos[r][anchor]]
            if quick:
                key = (-fill, ride, dur, r)
            elif saturated and (mode in (0, 2, 4) or mode % 5 == 0):
                # At saturation never consume extra vehicle minutes
                # merely to improve the anchor's ride.
                key = (dur, -fill, ride, r)
            elif mode == 0:
                key = (-t, dur, -fill, ride, r)
            elif mode == 1:
                key = (-fill, dur, ride, r)
            elif mode == 2:
                key = (-fill, -dur, ride, r)
            elif mode == 3:
                key = (dur / fill, -fill, ride, r)
            elif mode == 4:
                key = (-fill, -sum(P.mind[j] * min(P.Q, rem[j])
                                   for j, k in P.use[r]), ride, r)
            else:
                factor = rng.uniform(0.76, 1.24)
                if boundary is None and mode % 2:
                    key = (-fill * factor, -dur, ride, r)
                elif mode % 3 == 0:
                    key = (factor * dur / fill, -fill, ride, r)
                elif mode % 3 == 1:
                    key = (-fill * factor, dur, ride, r)
                else:
                    key = (dur * factor / (fill ** 0.65), -fill, r)
            if best is None or key < best:
                best = key
                chosen = (t, r)
        if chosen is None:
            break
        t, r = chosen
        if unused:
            unused -= 1
        else:
            heapq.heappop(boundaries)
        heapq.heappush(boundaries, -t)
        seats = P.Q
        b = [0] * len(P.st[r])
        h = []
        for j, k in P.use[r]:
            if rem[j]:
                tie = len(P.by[j]) if not random_tie else rng.random()
                heapq.heappush(h, (-latest[j], j != anchor, tie, k, j))
        changed = []
        while seats and h:
            _, _, tie, k, j = heapq.heappop(h)
            if not b[k]:
                changed.append(j)
            n = min(seats, top[j])
            seats -= n
            left -= n
            rem[j] -= n
            top[j] -= n
            b[k] += n
            if not top[j]:
                ptr[j] -= 1
                if ptr[j] >= 0:
                    latest[j], top[j] = P.coh[j][ptr[j]]
            if rem[j] and seats:
                heapq.heappush(h, (-latest[j], j != anchor, tie, k, j))
        for j in changed:
            version[j] += 1
            put(j)
        result.append((t, r, tuple(b)))
    result.sort(key=lambda z: (z[0], z[1]))
    return result, left


def _forward(P, mode, end):
    rng = P.rng
    arrivals = sorted((a, j, n) for j in P.active for a, n in P.coh[j])
    waiting = [0] * P.J
    first = [0] * P.J
    portions = [0] * P.J
    available = []
    unused = min(P.M, P.N)
    pending = set()
    idx = t = 0
    rows = []
    left = P.N
    while left:
        if len(rows) % 32 == 0:
            _check(end)
        if not unused:
            if not available:
                break
            t = max(t, available[0])
        if not pending and idx < len(arrivals):
            t = max(t, arrivals[idx][0])
        if t > P.L:
            break
        while idx < len(arrivals) and arrivals[idx][0] <= t:
            a, j, n = arrivals[idx]
            waiting[j] += n
            pending.add(j)
            idx += 1
        if not pending:
            break
        if len(pending) <= 400:
            anchor = min(pending, key=lambda j: (
                P.coh[j][first[j]][0], len(P.by[j]), -waiting[j], j))
        else:
            anchor = next(iter(pending))
        best = None
        selected = None
        choices = P.by[anchor]
        if len(choices) > 120:
            choices = choices[:24] + rng.sample(choices[24:], 88)
        for r in choices:
            fill = min(P.Q, sum(waiting[j] for j, k in P.use[r]))
            dur = P.d[r]
            c = P.rt[r][P.pos[r][anchor]]
            if mode == 0:
                key = (P.p * c + P.w * dur / fill, -fill, dur)
            elif mode == 1:
                key = (dur / fill, c, -fill)
            elif mode == 2:
                key = (-fill, c, dur)
            else:
                key = ((dur * P.w + c * P.p) * rng.uniform(.7, 1.3) / fill,
                       -fill)
            if best is None or key < best:
                best = key
                selected = (r, fill)
        if selected is None:
            break
        r, fill = selected
        if (mode >= 2 and fill * 2 < P.Q and idx < len(arrivals)
                and arrivals[idx][0] - t <= max(1, P.d[r] // 5)):
            t = arrivals[idx][0]
            continue
        b = [0] * len(P.st[r])
        seats = P.Q
        cand = [(P.coh[j][first[j]][0], j != anchor, P.rt[r][k], j, k)
                for j, k in P.use[r] if waiting[j]]
        for _, _, _, j, k in sorted(cand):
            take = min(waiting[j], seats)
            b[k] = take
            waiting[j] -= take
            seats -= take
            left -= take
            if not waiting[j]:
                pending.discard(j)
            while take:
                q = min(take, P.coh[j][first[j]][1] - portions[j])
                portions[j] += q
                take -= q
                if portions[j] == P.coh[j][first[j]][1]:
                    first[j] += 1
                    portions[j] = 0
            if not seats:
                break
        if unused:
            unused -= 1
        else:
            heapq.heappop(available)
        heapq.heappush(available, t + P.d[r])
        rows.append((t, r, tuple(b)))
    return rows, left


def _compress(P, rows, end, passes=4, use_flow=True):
    """Retiming is monotone: no trip moves past its old departure."""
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
            if i % 2048 == 0:
                _check(end)
            if unused:
                avail = 0
                unused -= 1
            else:
                avail = heapq.heappop(heap)
            nt = max(avail, a)
            if nt > t:
                return current
            heapq.heappush(heap, nt + P.d[r])
            shifted.append((nt, r, b))
        shifted.sort(key=lambda z: (z[0], z[1]))
        changed = shifted != current
        if changed:
            _keep(P, shifted)
        if use_flow:
            val = _flow(P, [(t, r) for t, r, b in shifted], end)
            if val is not None:
                _, loaded = val
                _keep(P, loaded)
                changed = changed or loaded != shifted
                shifted = loaded
        current = shifted
        if not changed:
            break
    return current


def _construct(P, end):
    start = _clock()
    early = min(end, start + max(0.6, min(3.0, (end - start) * .07)))
    if P.N <= P.M * P.Q:
        try:
            rows, left = _backward(P, 1, early, True)
            _keep(P, rows, bool(left))
            if not left:
                _compress(P, rows, early, 3, False)
        except Exception:
            pass
    for mode in range(30):
        if _clock() >= early:
            break
        try:
            if mode in (5, 7, 10, 14):
                rows, left = _forward(P, (5, 7, 10, 14).index(mode), early)
            else:
                rows, left = _backward(P, mode, early)
            if left:
                if P.best is None and P.N - left > P.partial_served:
                    _keep(P, rows, True)
            else:
                _keep(P, rows)
                _compress(P, rows, early, 3, False)
                if P.best and P.best["objective_value"] == P.lb:
                    return
        except Exception:
            pass
        if P.best is not None and mode >= 10:
            break


def _push(P, sched):
    heap = []
    out = []
    unused = min(P.M, len(sched))
    for t, r in sorted(sched):
        if unused:
            unused -= 1
        else:
            t = max(t, heapq.heappop(heap))
        if t > P.L:
            return None
        heapq.heappush(heap, t + P.d[r])
        out.append((t, r))
    return sorted(out)


def _right_pack(P, rows):
    """Push vehicle chains toward L, retaining the original trip order."""
    trips = _color(P, rows)
    if trips is None:
        return None
    boundary = {}
    out = []
    for z in reversed(trips):
        v, r = z["vehicle"], z["route"]
        t = P.L if v not in boundary else boundary[v] - P.d[r]
        if t < z["departure"]:
            return None
        boundary[v] = t
        out.append((t, r, tuple(z["board"])))
    return sorted(out, key=lambda z: (z[0], z[1]))


def _residual_repair(P, end, rounds=5):
    """
    Maximum-service flow exposes the actual residual, even when the
    greedy queue allocation hid a usable seat. Reroutes and shifts
    are evaluated against the entire passenger network, not just the
    missing destination.
    """
    if not P.partial_rows or P.best is not None:
        return
    rng = P.rng
    current = P.partial_rows[:]
    right = _right_pack(P, current)
    if right:
        current = right
    schedule = [(t, r) for t, r, b in current]
    val = _flow(P, schedule, end, True)
    if val is None:
        return
    missing_count, current, missing = val
    _keep(P, current, True)
    if not missing_count:
        exact = _flow(P, schedule, end)
        if exact:
            _keep(P, exact[1])
        return
    for loop in range(rounds):
        _check(end)
        schedule = [(t, r) for t, r, b in current]
        ready, _ = _fifo(P, current)
        if ready is None:
            return
        residual = sorted(missing, key=lambda j: (
            -P.times[j][-1], len(P.by[j]), -missing[j], j))
        if len(residual) > 16:
            residual = residual[:8] + rng.sample(residual[8:], 8)
        proposals = []
        n = len(current)
        indices = list(range(n))
        if n > 160:
            indices = rng.sample(indices, 140)
            indices += list(range(max(0, n - 20), n))
        for j in residual:
            _check(end)
            choices = P.by[j]
            if not choices:
                continue
            if len(choices) > 45:
                choices = choices[:20] + rng.sample(choices[20:], 20)
            first = P.times[j][0]
            last = P.times[j][-1]
            for r in choices[:4]:
                for t in sorted({first, last, P.L}):
                    proposals.append((-P.Q, (), ((t, r),)))
            for i in indices:
                t, r, b = current[i]
                if t < first:
                    continue
                load = sum(b)
                if j in P.pos[r] and load < P.Q:
                    proposals.append((-2 * P.Q, (i,), ((max(t, last), r),)))
                loaded = [s for s, k in P.use[r] if b[k]]
                for s in choices:
                    if s == r:
                        continue
                    if P.d[s] > P.d[r] and load == P.Q:
                        continue
                    kept = sum(b[P.pos[r][x]] for x in loaded if x in P.pos[s])
                    lost = load - kept
                    gain = min(missing[j], P.Q - kept) - lost
                    if gain < -1:
                        continue
                    score = (-gain + .06 * (P.d[s] - P.d[r])
                             + .02 * rng.random())
                    proposals.append((score, (i,), ((t, s),)))
                    if len(proposals) >= 7000:
                        break
                if len(proposals) >= 7000:
                    break
            if len(proposals) >= 7000:
                break
        # Shorten existing routes before inserting another trip.
        for i in indices[:80]:
            t, r, b = current[i]
            loaded = [j for j, k in P.use[r] if b[k]]
            if not loaded:
                continue
            anchor = min(loaded, key=lambda j: len(P.by[j]))
            for s in P.by[anchor][:16]:
                if P.d[s] >= P.d[r]:
                    break
                if all(j in P.pos[s] for j in loaded):
                    proposals.append((-.1 * (P.d[r] - P.d[s]), (i,),
                                      ((ready[i], s),)))
                    break
        proposals.sort(key=lambda z: z[0])
        if len(proposals) > 180:
            proposals = proposals[:110] + rng.sample(proposals[110:], 70)
        best = None
        seen = set()
        for score, delete, insert in proposals:
            if _clock() + max(.025, 3 * P.flow_time) >= end:
                break
            key = (delete, insert)
            if key in seen:
                continue
            seen.add(key)
            candidate = [z for i, z in enumerate(schedule) if i not in delete]
            candidate.extend(insert)
            candidate = _push(P, candidate)
            if candidate is None or candidate == schedule:
                continue
            evaluated = _flow(P, candidate, end, True)
            if evaluated is None:
                continue
            m, rows, miss = evaluated
            if m == 0:
                _keep(P, rows)
                exact = _flow(P, candidate, end)
                if exact:
                    _keep(P, exact[1])
                return
            if m < missing_count:
                _keep(P, rows, True)
                best = (m, rows, miss)
                break
            if m == missing_count and best is None:
                if (sum(P.d[r] for t, r in candidate) <
                        sum(P.d[r] for t, r in schedule)):
                    best = (m, rows, miss)
        if best is None:
            break
        missing_count, current, missing = best


def _feasibility_catalogue(P, end):
    """
    Feasibility-only dominance. A no-longer route containing every
    active stop of another route can carry its entire load. For Q=1,
    one shortest route per destination suffices.
    """
    if P.feas_routes is not None:
        return P.feas_routes
    if P.Q == 1:
        routes = sorted({P.by[j][0] for j in P.active if P.by[j]})
        P.feas_routes = routes
        return routes
    representative = {}
    for i, r in enumerate(P.routes):
        if i % 1024 == 0:
            _check(end)
        key = tuple(sorted(j for j, k in P.use[r]))
        old = representative.get(key)
        if old is None or (P.d[r], r) < (P.d[old], old):
            representative[key] = r
    ordered = sorted(representative.values(),
                     key=lambda r: (P.d[r], -len(P.use[r]), r))
    kept = []
    containing = defaultdict(list)
    for i, r in enumerate(ordered):
        if i % 256 == 0:
            _check(end)
        js = [j for j, k in P.use[r]]
        anchor = min(js, key=lambda j: len(containing[j]))
        dominated = False
        for s in containing[anchor][:80]:
            if len(P.use[s]) >= len(js) and all(j in P.pos[s] for j in js):
                dominated = True
                break
        if not dominated:
            kept.append(r)
            for j in js:
                containing[j].append(r)
    P.feas_routes = sorted(kept)
    return P.feas_routes


def _cp_module(P):
    if P.cp is None:
        from ortools.sat.python import cp_model
        P.cp = cp_model
    return P.cp


def _solver(P, cp, seconds, end, feasibility, offset=0):
    left = min(seconds, end - _clock() - .35)
    if left < .04:
        return None
    s = cp.CpSolver()
    s.parameters.num_workers = 2
    s.parameters.random_seed = (P.seed + offset) & 0x7fffffff
    s.parameters.max_time_in_seconds = left
    s.parameters.log_search_progress = False
    if feasibility:
        s.parameters.stop_after_first_solution = True
        s.parameters.linearization_level = 2
        s.parameters.symmetry_level = 1
    return s


def _bucket_rescue(P, end, seconds, variant=0):
    """
    Exact feasibility projection of the aggregate model.

    Push every chain right until its final departure is L and all
    earlier returns touch their successors. A nonfinal trip of duration
    d can be represented as a job of size d in reverse time. Its latest
    permitted reverse completion is L minus its passenger-release bucket.

    Within one release bucket, route/load choice is independent of the
    exact departure. Pool equal-duration slots and reconnect them to the
    integer route counts after the solve. No minute-by-route product is
    needed. Final trips consume a separate free terminal slot.
    """
    if _clock() + .35 >= end or not P.events:
        return False
    cp = _cp_module(P)
    routes = _feasibility_catalogue(P, end)
    if not routes:
        return False
    M = min(P.M, P.N)
    Q = P.Q
    if not M:
        return False
    raw_events = P.events
    # A restricted pass may coarsen releases upward; a decoded solution
    # always satisfies the original releases. Exact passes use every event.
    arc_count = sum(1 + len(P.use[r]) for r in routes)
    exact = True
    events = raw_events
    if len(events) * arc_count > 155000:
        count = max(1, 115000 // max(1, arc_count))
        step = (len(events) + count - 1) // count
        events = [events[min(i + step - 1, len(events) - 1)]
                  for i in range(0, len(events), step)]
        exact = False
    if len(events) * arc_count > 260000:
        return False
    # The last terminal bucket may contain riders from all releases.
    # A terminal trip need not consume any time before the deadline.
    terminal_a = events[-1]
    release = defaultdict(dict)
    for j in P.active:
        for a, q in P.coh[j]:
            i = bisect.bisect_left(events, a)
            z = release[events[i]]
            z[j] = z.get(j, 0) + q
    durations = sorted({P.d[r] for r in routes
                        if P.d[r] <= P.L - events[0]})
    feasible_pairs = sum(1 for a in events for d in durations if a + d <= P.L)
    if feasible_pairs * M > 190000:
        return False
    model = cp.CpModel()
    var = model.new_int_var
    add = model.add
    groups = []
    byduration = defaultdict(list)
    alln = []
    terminal = []
    inv = {j: 0 for j in P.active}
    cumul = {j: 0 for j in P.active}
    hintn = Counter()
    hinty = Counter()
    hint_slots = Counter()
    hint_source = P.partial_rows
    # Preserve the served subset as positive hints, including boards.
    # Unmentioned variables remain free, so missing demand can be inserted.
    if hint_source:
        colored = _color(P, hint_source)
        ready, _ = _fifo(P, hint_source)
        if colored and ready is not None:
            last_index = {}
            for i, tr in enumerate(colored):
                last_index[tr["vehicle"]] = i
            kept_set = set(routes)
            for i, tr in enumerate(colored):
                r = tr["route"]
                term = last_index[tr["vehicle"]] == i
                b = tr["board"]
                a = terminal_a if term else events[
                    bisect.bisect_left(events, ready[i])]
                loaded = [j for j, k in P.use[r] if b[k]]
                if r not in kept_set and loaded:
                    anchor = min(loaded, key=lambda j: len(P.by[j]))
                    alt = next((s for s in P.by[anchor]
                                if s in kept_set and P.d[s] <= P.d[r]
                                and all(j in P.pos[s] for j in loaded)), None)
                    if alt is None:
                        continue
                    original = r
                    r = alt
                    nb = [0] * len(P.st[r])
                    for j in loaded:
                        nb[P.pos[r][j]] = b[P.pos[original][j]]
                    b = nb
                if not term and a + P.d[r] > P.L:
                    continue
                key = (a, r, term)
                hintn[key] += 1
                for j, k in P.use[r]:
                    if b[k]:
                        hinty[a, r, term, k] += b[k]
                if not term:
                    hint_slots[a, P.d[r], tr["vehicle"]] += 1

    first = {j: events[bisect.bisect_left(events, P.times[j][0])]
             for j in P.active}
    for ii, a in enumerate(events):
        _check(end)
        for j, q in release[a].items():
            cumul[j] += q
        boarding = defaultdict(list)
        for ri, r in enumerate(routes):
            if ri % 512 == 0:
                _check(end)
            entries = [(j, k) for j, k in P.use[r] if first[j] <= a]
            if not entries:
                continue
            maxpass = sum(cumul[j] for j, k in entries)
            kinds = []
            if a + P.d[r] <= P.L:
                kinds.append(False)
            if a == terminal_a:
                kinds.append(True)
            for term in kinds:
                upper = min(maxpass, M if term else
                            M * ((P.L - a) // P.d[r]))
                if upper <= 0:
                    continue
                n = var(0, upper, "")
                ys = []
                for j, k in entries:
                    y = var(0, min(cumul[j], upper * Q), "")
                    boarding[j].append(y)
                    ys.append((k, y))
                    h = hinty.get((a, r, term, k), 0)
                    if h:
                        model.add_hint(y, min(h, cumul[j], upper * Q))
                load = sum(y for k, y in ys)
                if Q == 1:
                    add(load == n)
                else:
                    add(load >= n)
                    add(load <= Q * n)
                if term:
                    terminal.append(n)
                else:
                    byduration[a, P.d[r]].append(n)
                alln.append(n)
                groups.append((a, r, term, n, ys))
                h = hintn.get((a, r, term), 0)
                if h:
                    model.add_hint(n, min(upper, h))
        for j in P.active:
            if not cumul[j]:
                continue
            nxt = 0 if ii == len(events) - 1 else var(0, cumul[j], "")
            add(nxt + sum(boarding[j]) == inv[j] + release[a].get(j, 0))
            inv[j] = nxt
    if not terminal or not groups:
        return False
    add(sum(terminal) <= M)
    add(sum(alln) >= (P.N + Q - 1) // Q)
    # Every reverse-time job belongs to one vehicle. EDF in reverse
    # time is exact for fixed job assignment: the nested prefix-work
    # inequalities are both necessary and sufficient.
    slot_vars = []
    work = [0] * M
    byevent = defaultdict(list)
    for (a, d), counts in byduration.items():
        byevent[a].append((d, counts))
    totalwork = []
    for ii, a in enumerate(reversed(events)):
        _check(end)
        additions = [[] for _ in range(M)]
        for d, counts in byevent[a]:
            xs = []
            cap = (P.L - a) // d
            for v in range(M):
                x = var(0, cap, "")
                xs.append(x)
                additions[v].append(d * x)
                slot_vars.append((a, d, v, x))
                h = hint_slots.get((a, d, v), 0)
                if h:
                    model.add_hint(x, min(cap, h))
            add(sum(xs) == sum(counts))
            totalwork.append(d * sum(counts))
        for v in range(M):
            if additions[v]:
                nw = var(0, P.L - a, "")
                add(nw == work[v] + sum(additions[v]))
                work[v] = nw
    # Vehicle names are interchangeable. Relabeling by final reverse
    # workload is always possible, even with unequal release buckets.
    if variant % 2 == 0:
        for v in range(1, M):
            add(work[v - 1] >= work[v])
    if totalwork:
        add(sum(totalwork) <= M * (P.L - events[0]))
    # Strengthen the near-full fleet case without excluding partial loads.
    maxtrips = M * (1 + (P.L - events[0]) // P.dm)
    add(sum(alln) <= min(maxtrips, P.N))
    model.minimize(sum(alln))
    solver = _solver(P, cp, seconds, end, True, variant)
    if solver is None:
        return False
    status = solver.solve(model)
    if status == cp.INFEASIBLE and exact:
        P.proven = True
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return False
    _check(end)
    jobs = [[] for _ in range(M)]
    for a, d, v, x in slot_vars:
        count = int(solver.value(x))
        if count:
            jobs[v].extend([(a, d)] * count)
    slots = defaultdict(list)
    for chain in jobs:
        boundary = P.L
        for a, d in sorted(chain, reverse=True):
            boundary -= d
            if boundary < a:
                return False
            slots[a, d].append(boundary)
    terminal_count = sum(int(solver.value(x)) for x in terminal)
    slots[terminal_a, 0] = [P.L] * terminal_count
    rows = _decode_buckets(P, solver, groups, slots)
    if rows is None:
        return False
    # The CP model is itself an integral passenger flow. Preserve that
    # certificate before optional min-cost recovery.
    _keep(P, rows)
    if P.best is not None and _clock() + .08 < end:
        try:
            _compress(P, rows, end, 3, True)
        except Exception:
            pass
    return P.best is not None


def _event_grid(P, releases, routes, extra, upper, limit, end):
    seeds = sorted({a for a in releases if a <= upper} |
                   {t for t in extra if 0 <= t <= upper})
    if not seeds:
        return [], False
    if upper - seeds[0] + 1 <= limit:
        return list(range(seeds[0], upper + 1)), True
    durations = sorted({P.d[r] for r in routes})
    seen = set(seeds)
    h = seeds[:]
    heapq.heapify(h)
    exact = True
    work = 0
    while h:
        a = heapq.heappop(h)
        for d in durations:
            work += 1
            if work % 4096 == 0:
                _check(end)
            b = a + d
            if b > upper:
                break
            if b not in seen:
                if len(seen) >= limit:
                    exact = False
                    break
                seen.add(b)
                heapq.heappush(h, b)
        if not exact:
            break
    if not exact:
        seen = set(seeds)
        for d in durations[:12]:
            for a in seeds:
                b = a + d
                if b <= upper and len(seen) < limit:
                    seen.add(b)
        if durations:
            for a in seeds:
                b = a + durations[0]
                while b <= upper and len(seen) < limit:
                    seen.add(b)
                    b += durations[0]
                if len(seen) >= limit:
                    break
    return sorted(seen), exact


def _cp_repair(P, end, seconds, optimize, removed=None, budget=90000,
               variant=0):
    """
    Integer aggregate inventory and busy-interval model. Feasibility
    phases use the served subset of the partial construction as hints.
    """
    if _clock() + .2 >= end:
        return False, False
    cp = _cp_module(P)
    current = P.best_rows
    frozen = []
    hint = []
    if removed is None:
        pool = {j: P.coh[j] for j in P.active}
        hint = current if current is not None else P.partial_rows
    else:
        if not current:
            return False, False
        ready, pieces = _fifo(P, current, True)
        if ready is None:
            return False, False
        tmp = defaultdict(lambda: defaultdict(int))
        for i, row in enumerate(current):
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
    poolset = set(dests)
    if not optimize and removed is None:
        routes = _feasibility_catalogue(P, end)
        routes = sorted(set(routes) | {r for t, r, b in hint})
    else:
        routes = sorted({r for j in dests for r in P.by[j]})
    if not routes:
        return False, False
    live = {r: [(j, k) for j, k in P.use[r] if j in poolset]
            for r in routes}
    releases = sorted({a for j in dests for a, q in pool[j]})
    lower = releases[0]
    upper = P.L
    extra = {t for t, r, b in hint}
    if removed is not None:
        upper = min(P.L, max(t for t, r, b in hint) +
                    max(P.d[r] for t, r, b in hint))
        extra.update(t + P.d[r] for t, r, b in frozen
                     if lower <= t + P.d[r] <= upper)
    if not optimize:
        extra.add(P.L)
    cells = sum(len(z) + 1 for z in live.values()) + len(dests)
    grid, exact = _event_grid(P, releases, routes, extra, upper,
                              max(2, budget // max(1, cells)), end)
    if not grid:
        return False, False
    if len(grid) * cells > max(2 * budget, 145000):
        selected = {r for t, r, b in hint}
        for j in dests:
            choices = [r for r in P.by[j] if r in live]
            if choices:
                selected.add(choices[0])
                selected.add(min(choices, key=lambda r: (
                    -len(live[r]), P.d[r], r)))
                if optimize:
                    selected.add(min(choices, key=lambda r:
                                     P.rt[r][P.pos[r][j]]))
        routes = sorted(selected)
        exact = False
        cells = sum(len(live[r]) + 1 for r in routes) + len(dests)
        grid, _ = _event_grid(P, releases, routes, extra, upper,
                              max(2, budget // max(1, cells)), end)
    if not grid or len(grid) * cells > 240000:
        return False, False
    _check(end)
    model = cp.CpModel()
    var = model.new_int_var
    add = model.add
    first = {j: pool[j][0][0] for j in dests}
    releases_at = defaultdict(dict)
    for j in dests:
        for a, q in pool[j]:
            releases_at[a][j] = q
    hintn = Counter((t, r) for t, r, b in hint)
    hinty = Counter()
    for t, r, b in hint:
        for j, k in live[r]:
            hinty[t, r, k] += b[k]
    cumul = {j: 0 for j in dests}
    inv = {j: 0 for j in dests}
    starts = defaultdict(list)
    returns = defaultdict(list)
    variables = []
    objective = []
    alln = []
    maxfleet = min(P.M, N)
    count = 0
    for ii, t in enumerate(grid):
        _check(end)
        arrivals = releases_at.get(t, {})
        for j, q in arrivals.items():
            cumul[j] += q
        boarding = defaultdict(list)
        for r in routes:
            count += 1
            if count % 1024 == 0:
                _check(end)
            entries = [(j, k) for j, k in live[r] if first[j] <= t]
            if not entries:
                continue
            cap = min(maxfleet, sum(cumul[j] for j, k in entries))
            if cap <= 0:
                continue
            n = var(0, cap, "")
            ys = []
            for j, k in entries:
                y = var(0, min(cumul[j], P.Q * cap), "")
                ys.append((k, y))
                boarding[j].append(y)
                if optimize:
                    coeff = P.p * (P.rt[r][k] - P.minride[j])
                    if coeff:
                        objective.append(coeff * y)
                h = hinty.get((t, r, k), 0)
                if h or (optimize and hint):
                    model.add_hint(y, h)
            load = sum(y for k, y in ys)
            if P.Q == 1:
                add(load == n)
            else:
                add(load <= P.Q * n)
                add(load >= n)
            starts[t].append(n)
            returns[t + P.d[r]].append(n)
            variables.append((t, r, n, ys))
            alln.append(n)
            h = hintn.get((t, r), 0)
            if h or (optimize and hint):
                model.add_hint(n, h)
        for j in dests:
            if not cumul[j]:
                continue
            new = 0 if ii + 1 == len(grid) else var(0, cumul[j], "")
            add(new + sum(boarding[j]) == inv[j] + arrivals.get(j, 0))
            inv[j] = new
            if optimize and ii + 1 < len(grid):
                objective.append(P.w * (grid[ii + 1] - t) * new)
    if not variables:
        return False, False
    add(sum(alln) >= (N + P.Q - 1) // P.Q)
    frozen_delta = Counter()
    for t, r, b in frozen:
        frozen_delta[t] += 1
        frozen_delta[t + P.d[r]] -= 1
    busy = 0
    fixed = 0
    for i, t in enumerate(sorted(set(starts) | set(returns) |
                                 set(frozen_delta))):
        if i % 512 == 0:
            _check(end)
        fixed += frozen_delta.get(t, 0)
        if t > upper and not frozen:
            break
        residual = min(maxfleet, P.M - fixed)
        if residual < 0:
            return False, False
        nxt = var(0, residual, "")
        add(nxt == busy + sum(starts.get(t, ())) - sum(returns.get(t, ())))
        busy = nxt
    if optimize:
        expr = sum(objective)
        if hint:
            old = (sum(P.w * t * sum(b) + P.p * sum(
                q * c for q, c in zip(b, P.rt[r]))
                       for t, r, b in hint)
                   - P.w * sum(a * q for j in dests for a, q in pool[j])
                   - P.p * sum(total[j] * P.minride[j] for j in dests))
            if old <= 0:
                return False, removed is None and exact
            add(expr <= old)
        model.minimize(expr)
    else:
        model.minimize(sum(alln))
    solver = _solver(P, cp, seconds, end, not optimize, variant)
    if solver is None:
        return False, False
    status = solver.solve(model)
    is_global = removed is None and exact
    if status == cp.INFEASIBLE and is_global and not optimize:
        P.proven = True
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return False, False
    result = list(frozen)
    for i, (t, r, n, ys) in enumerate(variables):
        if i % 4096 == 0:
            _check(end)
        count = int(solver.value(n))
        if count:
            b = [0] * len(P.st[r])
            for k, y in ys:
                b[k] = int(solver.value(y))
            part = _split(P, t, r, count, b)
            if part is None:
                return False, False
            result.extend(part)
    improved = _keep(P, result)
    if _clock() + .08 < end:
        try:
            val = _flow(P, [(t, r) for t, r, b in result], end)
            if val is not None:
                improved = _keep(P, val[1]) or improved
        except Exception:
            pass
    return improved, bool(is_global and optimize and status == cp.OPTIMAL
                          and P.best is not None)


def _rescue(P, end):
    """Spend the remaining safe budget on complete service before quality."""
    if P.partial_rows:
        try:
            limit = min(end, _clock() + min(1.4, .055 * (end - _clock())))
            _residual_repair(P, limit, 5)
        except Exception:
            pass
    if P.best is not None:
        return
    trial = 0
    while P.best is None and not P.proven and _clock() + .45 < end:
        trial += 1
        left = end - _clock()
        try:
            if trial % 3 != 2:
                seconds = left * (.46 if trial == 1 else .67)
                _bucket_rescue(P, end, seconds, trial - 1)
            else:
                _cp_repair(P, end, left * .52, False,
                           budget=110000, variant=trial)
        except Exception:
            pass
        if P.best is not None or P.proven:
            break
        phase = min(end, _clock() + min(1.5, .14 * (end - _clock())))
        for k in range(36):
            if _clock() >= phase or P.best is not None:
                break
            try:
                if k % 7 == 6:
                    rows, left = _forward(P, 3 + trial, phase)
                else:
                    rows, left = _backward(P, 5 + trial * 37 + k, phase)
                if not left or P.N - left > P.partial_served:
                    _keep(P, rows, bool(left))
            except Exception:
                pass
        if P.best is None and P.partial_rows and _clock() + .2 < end:
            try:
                phase = min(end, _clock() + min(.8, .08 * (end - _clock())))
                _residual_repair(P, phase, 3)
            except Exception:
                pass


def _route_candidates(P, r, b, rng):
    loaded = [j for j, k in P.use[r] if b[k]]
    if not loaded:
        return []
    anchor = min(loaded, key=lambda j: len(P.by[j]))
    choices = P.by[anchor]
    if len(choices) > 60:
        choices = choices[:20] + rng.sample(choices[20:], 32)
    alternatives = []
    for s in choices:
        if s == r:
            continue
        pos = P.pos[s]
        if all(j in pos for j in loaded):
            delta = sum(b[P.pos[r][j]] *
                        (P.rt[s][pos[j]] - P.rt[r][P.pos[r][j]])
                        for j in loaded)
            alternatives.append((P.p * delta +
                                 .35 * P.w * (P.d[s] - P.d[r]), s))
    alternatives.sort()
    out = [s for score, s in alternatives[:5]]
    if len(choices) > 1:
        out.append(rng.choice(choices))
    return out


def _moves(P, rows, ready, events, index, rng):
    t, r, b = rows[index]
    n = len(rows)
    load = sum(b)
    moves = []
    loc = bisect.bisect_left(events, t)
    times = {ready[index]}
    if loc:
        times.add(events[loc - 1])
    hi = bisect.bisect_right(events, t)
    if hi < len(events):
        times.add(events[hi])
    if t:
        times.add(t - 1)
    if t < P.L:
        times.add(t + 1)
    for a in sorted(times):
        if a != t and 0 <= a <= P.L:
            moves.append(((a - t) * load * P.w, (index,), ((a, r),)))
    for s in _route_candidates(P, r, b, rng):
        if s == r:
            continue
        score = (P.d[s] - P.d[r]) * P.w
        for j, k in P.use[r]:
            if b[k]:
                kk = P.pos[s].get(j)
                score += b[k] * P.p * ((P.rt[s][kk] if kk is not None
                                        else P.rt[r][k] + 3) - P.rt[r][k])
        moves.append((score, (index,), ((t, s),)))
        if ready[index] < t:
            moves.append((score + (ready[index] - t) * load * P.w,
                          (index,), ((ready[index], s),)))
    if (n - 1) * P.Q >= P.N:
        moves.append((load * P.w, (index,), ()))
    if n < P.N:
        loaded = [j for j, k in P.use[r] if b[k]]
        if loaded:
            j = rng.choice(loaded)
            h = bisect.bisect_right(P.times[j], t) - 1
            if h >= 0:
                if h and rng.random() < .4:
                    h -= 1
                a = P.times[j][h]
                possible = P.by[j]
                shortest_ride = min(possible[:100], key=lambda s:
                                    P.rt[s][P.pos[s][j]])
                for s in dict.fromkeys((shortest_ride, possible[0], r)):
                    gain = (t - a) * P.w + P.p * (
                        P.rt[r][P.pos[r][j]] - P.rt[s][P.pos[s][j]])
                    moves.append((-gain, (), ((a, s),)))
    neighbors = []
    if index:
        neighbors.append(index - 1)
    if index + 1 < n:
        neighbors.append(index + 1)
    if n > 2:
        neighbors.append(rng.randrange(max(0, index - 5), min(n, index + 6)))
    for h in dict.fromkeys(neighbors):
        if h == index:
            continue
        u, s, c = rows[h]
        if s != r and u != t:
            moves.append((.1, (index, h), ((t, s), (u, r))))
        if load + sum(c) <= P.Q and (n - 1) * P.Q >= P.N:
            need = {j for j, k in P.use[r] if b[k]}
            need.update(j for j, k in P.use[s] if c[k])
            if need:
                anchor = min(need, key=lambda j: (len(P.by[j]), j))
                for route in P.by[anchor][:40]:
                    if all(j in P.pos[route] for j in need):
                        a = max(ready[index], ready[h])
                        moves.append((P.w * ((a - t) * load +
                                              (a - u) * sum(c)),
                                      (index, h), ((a, route),)))
                        break
    rng.shuffle(moves)
    moves.sort(key=lambda z: z[0])
    return moves


def _local(P, end, max_calls):
    """First improvement, exact load evaluation, protected restarts."""
    if not P.best_rows:
        return
    rng = P.rng
    current = P.best_rows[:]
    current_cost = P.best["objective_value"]
    calls = 0
    stagnation = 0
    tabu = set()
    while calls < max_calls and _clock() + .04 < end:
        if P.best["objective_value"] == P.lb:
            return
        ready, _ = _fifo(P, current)
        if ready is None:
            return
        schedule = [(t, r) for t, r, b in current]
        events = sorted(set(P.events) |
                        {t + P.d[r] for t, r in schedule if t + P.d[r] <= P.L})
        order = list(range(len(current)))
        rng.shuffle(order)
        if len(order) > 1500:
            order = order[:1500]
        improved = False
        before = calls
        for index in order:
            if calls >= max_calls or _clock() + max(.025, 3 * P.flow_time) >= end:
                return
            proposals = _moves(P, current, ready, events, index, rng)
            if len(proposals) > 11:
                proposals = proposals[:7] + rng.sample(proposals[7:], 4)
            for score, delete, insert in proposals:
                if calls >= max_calls or _clock() + max(.02, 3 * P.flow_time) >= end:
                    return
                key = (tuple(schedule[k] for k in delete), insert)
                if key in tabu:
                    continue
                tabu.add(key)
                if len(tabu) > 15000:
                    tabu.clear()
                cand = [z for i, z in enumerate(schedule) if i not in delete]
                cand.extend(insert)
                cand.sort()
                if cand == schedule:
                    continue
                if not _fleet_ok(P, cand):
                    if score > 0 and rng.random() < .75:
                        continue
                    cand = _push(P, cand)
                    if cand is None or cand == schedule:
                        continue
                calls += 1
                val = _flow(P, cand, end)
                if val is None:
                    continue
                cost, trial = val
                if cost < current_cost:
                    trips = _color(P, trial)
                    checked = _validate(P, trips) if trips is not None else None
                    if checked is None or checked[0] != cost:
                        continue
                    _keep(P, trial)
                    current = trial
                    current_cost = cost
                    if _clock() + .025 < end:
                        compressed = _compress(P, trial, end, 2, False)
                        z = _row_cost(P, compressed)
                        if z <= current_cost:
                            current, current_cost = compressed, z
                    tabu.clear()
                    improved = True
                    break
            if improved:
                break
        if improved:
            stagnation = 0
            continue
        stagnation += 1
        if stagnation > 5 or (before == calls and stagnation > 1):
            return
        current = P.best_rows[:]
        current_cost = P.best["objective_value"]
        schedule = [(t, r) for t, r, b in current]
        tabu.clear()
        for attempt in range(6):
            if _clock() + .03 >= end or calls >= max_calls:
                return
            cand = schedule[:]
            for i in rng.sample(range(len(cand)), min(len(cand), rng.randint(3, 8))):
                t, r = cand[i]
                if rng.random() < .45:
                    alt = _route_candidates(P, r, current[i][2], rng)
                    if alt:
                        r = rng.choice(alt)
                k = bisect.bisect_left(events, t)
                if events:
                    t = events[max(0, min(len(events) - 1, k + rng.randint(-2, 2)))]
                cand[i] = (t, r)
            cand = _push(P, cand)
            if cand is None or cand == schedule:
                continue
            calls += 1
            val = _flow(P, cand, end)
            if val is not None:
                cost, trial = val
                if cost <= current_cost + max(5, (current_cost - P.lb) // 6):
                    trips = _color(P, trial)
                    checked = _validate(P, trips) if trips is not None else None
                    if checked is None or checked[0] != cost:
                        continue
                    _keep(P, trial)
                    current, current_cost = trial, cost
                    break


def _window(P, end, iteration):
    rows = P.best_rows
    if not rows or len(rows) < 2:
        return False
    rng = P.rng
    n = len(rows)
    ready, _ = _fifo(P, rows)
    if ready is None:
        return False
    size = min(n, rng.randint(5, 20))
    if iteration % 3 == 0:
        sample = rng.sample(range(n), min(90, n))
        center = max(sample, key=lambda i:
                     (rows[i][0] - ready[i]) * sum(rows[i][2]) +
                     sum((P.rt[rows[i][1]][k] - P.minride[j]) *
                         rows[i][2][k] for j, k in P.use[rows[i][1]]))
    else:
        center = rng.randrange(n)
    if iteration % 3 == 2:
        t, r, b = rows[center]
        dests = {j for j, k in P.use[r] if b[k]}
        selected = {center}
        for h in range(1, min(n, 4 * size)):
            for i in (center - h, center + h):
                if 0 <= i < n:
                    a, s, c = rows[i]
                    if any(j in dests and c[k] for j, k in P.use[s]):
                        selected.add(i)
                        if len(selected) >= size:
                            break
            if len(selected) >= size:
                break
    else:
        a = max(0, min(n - size, center - rng.randrange(size)))
        selected = set(range(a, a + size))
    if len(selected) < 2:
        return False
    improved, _ = _cp_repair(P, end, min(1.35, end - _clock() - .4),
                             True, selected, budget=21000, variant=iteration)
    return improved


def _improve(P, end):
    if not P.best_rows or P.best["objective_value"] == P.lb:
        return
    try:
        _compress(P, P.best_rows, min(end, _clock() + 2.5), 5, True)
    except Exception:
        pass
    if P.best["objective_value"] == P.lb or _clock() + .2 >= end:
        return
    try:
        local_end = min(end, _clock() + min(4.5, .16 * (end - _clock())))
        _local(P, local_end, 3500)
    except Exception:
        pass
    if P.best["objective_value"] == P.lb or _clock() + .4 >= end:
        return
    exact_done = False
    estimated = (P.arcs + len(P.routes) + len(P.active)) * (
        P.L - P.events[0] + 1)
    try:
        if estimated <= 180000 or len(P.events) <= 100:
            remain = end - _clock()
            allowance = min(25.0, remain * (.72 if estimated < 40000 else .4))
            if allowance > .35:
                _, exact_done = _cp_repair(P, end, allowance, True,
                                            budget=95000)
    except Exception:
        pass
    if exact_done or P.best["objective_value"] == P.lb:
        return
    last = P.best["objective_value"]
    stale = 0
    for iteration in range(60):
        if _clock() + .4 >= end or P.best["objective_value"] == P.lb:
            break
        try:
            _local(P, min(end, _clock() + 1.65), 1400)
        except Exception:
            pass
        if _clock() + .65 < end:
            try:
                _window(P, end, iteration)
            except Exception:
                pass
        if last == P.best["objective_value"]:
            stale += 1
        else:
            stale = 0
            last = P.best["objective_value"]
        if stale >= 12:
            break
        if stale and stale % 4 == 0 and _clock() + .1 < end:
            try:
                limit = min(end, _clock() + .5)
                if iteration % 8:
                    rows, left = _forward(P, 3 + iteration, limit)
                else:
                    rows, left = _backward(P, 10 + iteration, limit)
                if not left:
                    _keep(P, rows)
                    _compress(P, rows, limit, 2, True)
            except Exception:
                pass


def _run(P):
    if not P.N:
        _keep(P, [])
        return
    reserve = min(3.0, .3 + .000017 * (
        len(P.events) + len(P.active) + (P.N + P.Q - 1) // P.Q))
    end = P.end - reserve
    try:
        _construct(P, end)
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
