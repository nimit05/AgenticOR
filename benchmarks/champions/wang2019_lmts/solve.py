def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
import math
import random
import heapq
import bisect
from collections import defaultdict, deque


class _Data:
    def __init__(self, instance, deadline):
        self.instance = instance
        self.deadline = deadline
        self.M = instance["fleet_size"]
        self.Q = instance["capacity"]
        self.H = instance["last_departure"]
        self.w = instance["wait_weight"]
        self.b = instance["ride_weight"]
        self.routes = instance["routes"]
        self.J = len(instance["arrivals"][0]["counts"]) if instance["arrivals"] else 0
        self.arr = defaultdict(dict)
        self.D = [0] * self.J
        self.K = 0
        for i, row in enumerate(instance["arrivals"]):
            if i % 256 == 0 and time.monotonic() >= deadline:
                raise TimeoutError
            t = row["time"]
            a = self.arr[t]
            for j, n in enumerate(row["counts"]):
                if n:
                    a[j] = a.get(j, 0) + n
                    self.D[j] += n
                    self.K += t * n
        self.arr = {t: self.arr[t] for t in sorted(self.arr) if self.arr[t]}
        self.times = list(self.arr)
        self.N = sum(self.D)
        self.active = [j for j, n in enumerate(self.D) if n]
        self.batch = [[] for _ in range(self.J)]
        self.cum = [[] for _ in range(self.J)]
        for t, row in self.arr.items():
            for j, n in row.items():
                self.batch[j].append((t, n))
                c = self.cum[j]
                c.append(n + (c[-1] if c else 0))
        self.stops = []
        self.duration = []
        self.ride = []
        self.pos = []
        self.by = [[] for _ in range(self.J)]
        self.usable = []
        self.minride = [10**30] * self.J
        self.E = 0
        for r, route in enumerate(self.routes):
            if r % 512 == 0 and time.monotonic() >= deadline:
                raise TimeoutError
            stops = tuple(j for j in route["stops"] if self.D[j])
            self.stops.append(stops)
            self.duration.append(route["duration"])
            self.pos.append({j: k for k, j in enumerate(route["stops"])})
            h = dict(zip(route["stops"], route["ride_times"]))
            self.ride.append(h)
            if not stops:
                continue
            self.usable.append(r)
            self.E += len(stops)
            for j in stops:
                self.by[j].append(r)
                self.minride[j] = min(self.minride[j], h[j])
        for j in self.active:
            self.by[j].sort(key=lambda r: (
                self.duration[r], self.ride[r][j], -len(self.stops[r]), r))
        self.lower = self.b * sum(self.D[j] * self.minride[j] for j in self.active)
        self.dmin = min((self.duration[r] for r in self.usable), default=1)
        self.dmax = max((self.duration[r] for r in self.usable), default=1)
        self.fleet = min(self.M, self.N)
        self.best = None
        self.best_slots = None
        self.rng = random.Random(192019)
        self.flow_module = None
        self.cp_module = None


def _validate(instance, trips):
    try:
        if not isinstance(trips, list):
            return None
        arrivals = instance["arrivals"]
        J = len(arrivals[0]["counts"]) if arrivals else 0
        routes = instance["routes"]
        M = instance["fleet_size"]
        H = instance["last_departure"]
        Q = instance["capacity"]
        events = defaultdict(dict)
        release_sum = 0
        for row in arrivals:
            t = row["time"]
            delta = events[t]
            for j, n in enumerate(row["counts"]):
                if n:
                    delta[j] = delta.get(j, 0) + n
                    release_sum += t * n
        fleet = defaultdict(list)
        boarding_sum = 0
        riding = 0
        for trip in trips:
            if not isinstance(trip, dict):
                return None
            v = trip["vehicle"]
            t = trip["departure"]
            r = trip["route"]
            if type(v) is not int or not 0 <= v < M:
                return None
            if type(t) is not int or not 0 <= t <= H:
                return None
            if type(r) is not int or not 0 <= r < len(routes):
                return None
            route = routes[r]
            board = trip["board"]
            if not isinstance(board, list) or len(board) != len(route["stops"]):
                return None
            if any(type(n) is not int or n < 0 for n in board):
                return None
            load = sum(board)
            if not 1 <= load <= Q:
                return None
            fleet[v].append((t, t + route["duration"]))
            boarding_sum += t * load
            delta = events[t]
            for j, h, n in zip(route["stops"], route["ride_times"], board):
                if n:
                    if not 0 <= j < J:
                        return None
                    delta[j] = delta.get(j, 0) - n
                    riding += h * n
        for intervals in fleet.values():
            end = 0
            for t, u in sorted(intervals):
                if t < end:
                    return None
                end = u
        queue = [0] * J
        for t in sorted(events):
            for j, delta in events[t].items():
                queue[j] += delta
                if queue[j] < 0:
                    return None
        if any(queue):
            return None
        return (instance["wait_weight"] * (boarding_sum - release_sum)
                + instance["ride_weight"] * riding)
    except Exception:
        return None


def _partition(d, groups):
    slots = []
    for (t, r), quantities in sorted(groups.items()):
        board = {}
        room = d.Q
        for j in d.stops[r]:
            n = quantities.get(j, 0)
            while n > 0:
                take = min(n, room)
                board[j] = take
                room -= take
                n -= take
                if not room:
                    slots.append((t, r, board))
                    board = {}
                    room = d.Q
        if board:
            slots.append((t, r, board))
    return slots


def _groups(slots):
    groups = {}
    for t, r, board in slots:
        q = groups.setdefault((t, r), {})
        for j, n in board.items():
            if n:
                q[j] = q.get(j, 0) + n
    return groups


def _reconstruct(d, slots):
    heap = []
    next_id = 0
    trips = []
    ordered = sorted(slots, key=lambda x: (x[0], x[1]))
    for t, r, passengers in ordered:
        if heap and heap[0][0] <= t:
            _, v = heapq.heappop(heap)
        elif next_id < d.M:
            v = next_id
            next_id += 1
        else:
            return None
        board = [0] * len(d.routes[r]["stops"])
        for j, n in passengers.items():
            board[d.pos[r][j]] = int(n)
        trips.append({"vehicle": v, "departure": int(t),
                      "route": int(r), "board": board})
        heapq.heappush(heap, (t + d.duration[r], v))
    return trips


def _cost(d, slots):
    total = -d.w * d.K
    for t, r, board in slots:
        total += sum(n * (d.w * t + d.b * d.ride[r][j])
                     for j, n in board.items())
    return total


def _offer(d, slots):
    if slots is None:
        return False
    try:
        if d.best is not None and _cost(d, slots) >= d.best["objective_value"]:
            return False
        trips = _reconstruct(d, slots)
        if trips is None:
            return False
        cost = _validate(d.instance, trips)
        if cost is None:
            return False
        if d.best is None or cost < d.best["objective_value"]:
            d.best = {"objective_value": cost, "trips": trips}
            d.best_slots = sorted(slots, key=lambda x: (x[0], x[1]))
            return True
    except Exception:
        return False
    return False


def _fifo_chunks(d, slots, selected=None):
    ptr = [0] * d.J
    used = [0] * d.J
    latest = []
    residual = defaultdict(dict)
    for i, (t, r, board) in enumerate(slots):
        if i % 1024 == 0 and time.monotonic() >= d.deadline:
            raise TimeoutError
        release = 0
        for j, count in board.items():
            n = count
            while n:
                a, size = d.batch[j][ptr[j]]
                if a > t:
                    raise ValueError
                take = min(n, size - used[j])
                if selected is not None and i in selected:
                    row = residual[a]
                    row[j] = row.get(j, 0) + take
                release = max(release, a)
                n -= take
                used[j] += take
                if used[j] == size:
                    ptr[j] += 1
                    used[j] = 0
        latest.append(release)
    return latest, residual


# EVOLVE-BLOCK-START
def _candidate_routes(d, j, limit, randomized):
    routes = d.by[j]
    if len(routes) <= limit:
        return routes
    a = limit // 2
    result = routes[:a]
    if randomized:
        result.extend(d.rng.sample(routes[a:], limit - a))
    else:
        step = max(1, (len(routes) - a) // max(1, limit - a))
        result.extend(routes[a::step][:limit - a])
    return result


def _backward(d, mode, until):
    if not d.fleet:
        return None
    rng = d.rng
    remaining = d.D[:]
    top = [-1] * d.J
    versions = [0] * d.J
    demand_heap = []
    randomize = mode >= 4
    scarcity = [1.0 / max(1, len(d.by[j])) for j in range(d.J)]
    jitter = [rng.random() if randomize else 0.0 for _ in range(d.J)]

    def refresh(j):
        versions[j] += 1
        n = remaining[j]
        if not n:
            top[j] = -1
            return
        k = bisect.bisect_left(d.cum[j], n)
        a = d.batch[j][k][0]
        top[j] = a
        size = n - (d.cum[j][k - 1] if k else 0)
        if mode % 4 == 2:
            key = (-a, -size, len(d.by[j]), jitter[j])
        elif randomize:
            key = (-a, len(d.by[j]) * (0.45 + jitter[j]), -size, j)
        else:
            key = (-a, len(d.by[j]), -size, j)
        heapq.heappush(demand_heap, (key, j, versions[j]))

    for j in d.active:
        refresh(j)
    sentinel = d.H + d.dmax + 1
    fleet = [(-sentinel, v) for v in range(d.fleet)]
    heapq.heapify(fleet)
    chains = [[] for _ in range(d.fleet)]
    history = []
    total = d.N
    attempts = 0
    rollbacks = 0
    banned = set()
    route_limit = 100 if d.E < 30000 else 36
    style = mode % 4
    duration_weight = (0.42, 1.15, 0.12, 0.66)[style]
    ride_weight = (0.20, 0.10, 0.45, 0.75)[style]
    if randomize:
        duration_weight *= rng.uniform(0.55, 1.65)
        ride_weight *= rng.uniform(0.5, 1.6)

    while total:
        attempts += 1
        if attempts % 16 == 1 and time.monotonic() >= until:
            return None
        while demand_heap and demand_heap[0][2] != versions[demand_heap[0][1]]:
            heapq.heappop(demand_heap)
        if not demand_heap:
            return None
        j = demand_heap[0][1]
        a = top[j]
        neg_s, v = fleet[0]
        s = -neg_s
        final = s == sentinel
        candidates = []
        if final or s >= a + d.dmin:
            for idx, r in enumerate(_candidate_routes(d, j, route_limit, randomize)):
                if idx % 64 == 63 and time.monotonic() >= until:
                    return None
                if r in banned:
                    continue
                dur = d.duration[r]
                t = d.H if final else s - dur
                if t < a:
                    continue
                stops = d.stops[r]
                anchor = min(d.Q, remaining[j])
                if style in (0, 2) and len(stops) > 1:
                    k = bisect.bisect_left(d.cum[j], remaining[j])
                    anchor = min(d.Q, remaining[j] -
                                 (d.cum[j][k - 1] if k else 0))
                board = {j: anchor}
                room = d.Q - anchor
                if room:
                    others = [z for z in stops if remaining[z] and z != j]
                    if remaining[j] > anchor:
                        others.append(j)
                    if style == 3:
                        others.sort(key=lambda z: (
                            -top[z], d.ride[r][z] - d.minride[z],
                            -scarcity[z], -remaining[z], z))
                    else:
                        others.sort(key=lambda z: (
                            -top[z], -scarcity[z], -remaining[z], z))
                    for z in others:
                        avail = remaining[z] - board.get(z, 0)
                        if not avail:
                            continue
                        if style == 3 and top[z] + d.dmin < a and not final:
                            continue
                        take = min(room, avail)
                        board[z] = board.get(z, 0) + take
                        room -= take
                        if not room:
                            break
                load = d.Q - room
                extra = sum(n * (d.ride[r][z] - d.minride[z])
                            for z, n in board.items())
                late = sum(n for z, n in board.items() if top[z] == a)
                scarce = sum(n * scarcity[z] for z, n in board.items())
                benefit = load + 0.22 * late + 0.25 * scarce
                penalty = 1.0 + duration_weight * (dur / d.dmin - 1.0)
                if final:
                    penalty = 1.0 + 0.12 * (penalty - 1.0)
                penalty += ride_weight * d.b * extra / (
                    max(1, load) * d.w * d.dmin)
                score = benefit / penalty
                if randomize:
                    score *= rng.uniform(0.83, 1.17)
                candidates.append((score, load, -extra, -dur, -r, t, board))
        if not candidates:
            if not history or rollbacks >= (4 if randomize else 2):
                return None
            rollbacks += 1
            depth = min(len(history), 1 + (rng.randrange(4) if randomize else 0))
            for _ in range(depth):
                old_s, old_v, old_r, old_board, old_banned = history.pop()
                chains[old_v].pop()
                for z, n in old_board.items():
                    remaining[z] += n
                    total += n
                    refresh(z)
            fleet = [(-(chain[-1][0] if chain else sentinel), vv)
                     for vv, chain in enumerate(chains)]
            heapq.heapify(fleet)
            banned = old_banned | {old_r}
            continue
        chosen = max(candidates, key=lambda x: x[:5])
        _, load, _, _, neg_r, t, board = chosen
        r = -neg_r
        heapq.heapreplace(fleet, (-t, v))
        chains[v].append((t, r, board, a))
        history.append((s, v, r, board, banned))
        banned = set()
        for z, n in board.items():
            remaining[z] -= n
            total -= n
            refresh(z)
        if len(demand_heap) > 6 * (len(d.active) + 100):
            demand_heap = [item for item in demand_heap
                           if item[2] == versions[item[1]]]
            heapq.heapify(demand_heap)

    slots = []
    for chain in chains:
        available = 0
        for latest, r, board, release in reversed(chain):
            t = max(available, release)
            if t > latest:
                return None
            slots.append((t, r, board))
            available = t + d.duration[r]
    return slots


def _forward(d, mode, until):
    rng = d.rng
    fleet = [(0, v) for v in range(d.fleet)]
    heapq.heapify(fleet)
    queues = [deque() for _ in range(d.J)]
    counts = [0] * d.J
    version = [0] * d.J
    priorities = []
    waiting = 0
    ai = 0
    total = d.N
    slots = []
    randomize = mode >= 4
    style = mode % 4
    duration_factor = (0.58, 1.0, 0.21, 0.42)[style]
    ride_factor = (0.7, 0.32, 1.3, 0.85)[style]
    if randomize:
        duration_factor *= rng.uniform(0.4, 1.7)
        ride_factor *= rng.uniform(0.4, 1.6)

    def update(j):
        version[j] += 1
        if counts[j]:
            heapq.heappush(priorities, (
                queues[j][0][0], len(d.by[j]), -counts[j], j, version[j]))

    def release(t):
        nonlocal ai, waiting
        while ai < len(d.times) and d.times[ai] <= t:
            a = d.times[ai]
            for z, n in d.arr[a].items():
                queues[z].append([a, n])
                counts[z] += n
                waiting += n
                update(z)
            ai += 1

    iterations = 0
    while total:
        iterations += 1
        if iterations % 16 == 1 and time.monotonic() >= until:
            return None
        t, v = heapq.heappop(fleet)
        if not waiting and ai < len(d.times):
            t = max(t, d.times[ai])
        if t > d.H:
            return None
        release(t)
        if not waiting:
            return None
        if style == 3 and ai < len(d.times):
            next_t = d.times[ai]
            if (waiting < d.Q and next_t - t <= max(1, d.dmin // 4)
                    and next_t <= d.H):
                t = next_t
                release(t)
        while priorities and priorities[0][4] != version[priorities[0][3]]:
            heapq.heappop(priorities)
        if not priorities:
            return None
        if d.E <= 1500:
            routes = d.usable
        else:
            picked = []
            while priorities and len(picked) < 7:
                item = heapq.heappop(priorities)
                if item[4] == version[item[3]]:
                    picked.append(item)
            route_set = set()
            for item in picked:
                route_set.update(_candidate_routes(d, item[3], 32, randomize))
                heapq.heappush(priorities, item)
            routes = sorted(route_set)
        best = None
        best_board = None
        best_r = None
        future = total - waiting
        future_slots = None
        if future and len(fleet) <= 100 and ai < len(d.times):
            wave = d.times[ai]
            future_slots = sum(
                1 + (d.H - max(u, wave)) // d.dmin
                for u, _ in fleet if max(u, wave) <= d.H)
        for k, r in enumerate(routes):
            if k % 256 == 255 and time.monotonic() >= until:
                return None
            stops = [z for z in d.stops[r] if counts[z]]
            if not stops:
                continue
            h = d.ride[r]
            stops.sort(key=lambda z: (
                queues[z][0][0] * d.w + d.b * (h[z] - d.minride[z]),
                len(d.by[z]), -counts[z], z))
            board = {}
            room = d.Q
            gain = 0.0
            excess = 0
            for z in stops:
                n = min(counts[z], room)
                age = t - queues[z][0][0]
                ex = h[z] - d.minride[z]
                gain += n * (1.0 + 0.65 * age / d.dmin +
                             0.12 / len(d.by[z]))
                excess += n * ex
                board[z] = n
                room -= n
                if not room:
                    break
            load = d.Q - room
            dur = d.duration[r]
            score = gain / (1.0 + duration_factor * (dur / d.dmin - 1)
                            + ride_factor * d.b * excess /
                            (d.w * d.dmin * max(1, load)))
            if future_slots is not None:
                avail = max(t + dur, d.times[ai])
                own = 1 + (d.H - avail) // d.dmin if avail <= d.H else 0
                if (future_slots + own) * d.Q < future:
                    score *= 0.001
            if randomize:
                score *= rng.uniform(0.85, 1.15)
            key = (score, load, -excess, -dur, -r)
            if best is None or key > best:
                best = key
                best_board = board
                best_r = r
        if best_board is None:
            return None
        slots.append((t, best_r, best_board))
        for z, n in best_board.items():
            counts[z] -= n
            total -= n
            waiting -= n
            while n:
                front = queues[z][0]
                take = min(n, front[1])
                front[1] -= take
                n -= take
                if not front[1]:
                    queues[z].popleft()
            update(z)
        heapq.heappush(fleet, (t + d.duration[best_r], v))
        if len(priorities) > 6 * (len(d.active) + 100):
            priorities = [x for x in priorities if x[4] == version[x[3]]]
            heapq.heapify(priorities)
    return slots


def _compress(d, slots, change_routes=True):
    if not slots:
        return slots
    ordered = sorted(slots, key=lambda x: (x[0], -sum(x[2].values()), x[1]))
    latest, _ = _fifo_chunks(d, ordered)
    heap = [(0, v) for v in range(min(d.fleet, len(ordered)))]
    heapq.heapify(heap)
    result = []
    for i, (old_t, r, board) in enumerate(ordered):
        if i % 128 == 0 and time.monotonic() >= d.deadline:
            return None
        available, v = heapq.heappop(heap)
        t = max(available, latest[i])
        if t > old_t:
            return None
        if change_routes:
            anchor = min(board, key=lambda j: (len(d.by[j]), j))
            current = sum(d.ride[r][j] * n for j, n in board.items())
            key = (current, d.duration[r], r)
            chosen = r
            for rr in _candidate_routes(d, anchor, 72, False):
                if d.duration[rr] > d.duration[r]:
                    continue
                h = d.ride[rr]
                if not all(j in h for j in board):
                    continue
                alt = (sum(h[j] * n for j, n in board.items()),
                       d.duration[rr], rr)
                if alt < key:
                    key = alt
                    chosen = rr
            r = chosen
        heapq.heappush(heap, (t + d.duration[r], v))
        result.append((t, r, board))
    return result


def _polish(d, slots, passes=2):
    if slots is None:
        return
    _offer(d, slots)
    for _ in range(passes):
        if time.monotonic() >= d.deadline - 0.12:
            return
        compact = _partition(d, _groups(slots))
        shifted = _compress(d, compact)
        if shifted is None:
            return
        _offer(d, shifted)
        if _cost(d, shifted) >= _cost(d, slots) and len(shifted) >= len(slots):
            break
        slots = shifted


def _flow_improve(d, slots, until):
    if (not slots or time.monotonic() >= until - 0.20
            or len(slots) > 14000):
        return None
    if d.flow_module is None:
        from ortools.graph.python import min_cost_flow
        d.flow_module = min_cost_flow
    multiplicity = defaultdict(int)
    for t, r, board in slots:
        multiplicity[t, r] += 1
    size = sum(len(d.stops[r]) for t, r in multiplicity)
    if size + sum(len(d.batch[j]) for j in d.active) > 45000:
        return None
    if time.monotonic() >= until - 0.15:
        return None
    flow = d.flow_module.SimpleMinCostFlow()
    groups = sorted(multiplicity)
    sink = 0
    next_node = 1
    group_nodes = {}
    times = {j: set(a for a, n in d.batch[j]) for j in d.active}
    for i, (t, r) in enumerate(groups):
        if i % 256 == 0 and time.monotonic() >= until - 0.15:
            return None
        node = next_node
        next_node += 1
        group_nodes[t, r] = node
        flow.add_arc_with_capacity_and_unit_cost(
            node, sink, d.Q * multiplicity[t, r], 0)
        for j in d.stops[r]:
            if d.batch[j][0][0] <= t:
                times[j].add(t)
    nodes = {}
    for i, j in enumerate(d.active):
        if i % 128 == 0 and time.monotonic() >= until - 0.15:
            return None
        last = None
        for t in sorted(times[j]):
            node = next_node
            next_node += 1
            nodes[j, t] = node
            n = d.arr.get(t, {}).get(j, 0)
            if n:
                flow.set_node_supply(node, n)
            if last is not None:
                flow.add_arc_with_capacity_and_unit_cost(
                    nodes[j, last], node, d.D[j], d.w * (t - last))
            last = t
    arcs = []
    for i, (t, r) in enumerate(groups):
        if i % 256 == 0 and time.monotonic() >= until - 0.15:
            return None
        for j in d.stops[r]:
            source = nodes.get((j, t))
            if source is None:
                continue
            arc = flow.add_arc_with_capacity_and_unit_cost(
                source, group_nodes[t, r],
                min(d.D[j], d.Q * multiplicity[t, r]),
                d.b * (d.ride[r][j] - d.minride[j]))
            arcs.append((arc, t, r, j))
    flow.set_node_supply(sink, -d.N)
    if time.monotonic() >= until - max(0.20, size / 20000):
        return None
    if flow.solve() != flow.OPTIMAL:
        return None
    loads = {}
    for arc, t, r, j in arcs:
        n = flow.flow(arc)
        if n:
            loads.setdefault((t, r), {})[j] = int(n)
    return _partition(d, loads)


def _flow_rounds(d, until, rounds=3):
    for _ in range(rounds):
        if d.best_slots is None or time.monotonic() >= until - 0.3:
            return
        old = d.best["objective_value"]
        result = _flow_improve(d, d.best_slots, until)
        if result is None:
            return
        _polish(d, result)
        if d.best["objective_value"] >= old:
            return


def _calendar(releases, durations, lo, hi, limit, until, required=()):
    events = {t for t in required if lo <= t <= hi}
    events.update(t for t in releases if lo <= t <= hi)
    events.add(lo)
    events.add(hi)
    if len(events) > limit:
        return None
    heap = list(events)
    heapq.heapify(heap)
    ds = sorted(set(durations))
    iterations = 0
    while heap:
        t = heapq.heappop(heap)
        iterations += 1
        if iterations % 64 == 0 and time.monotonic() >= until:
            return None
        for dur in ds:
            u = t + dur
            if u > hi:
                break
            if u not in events:
                events.add(u)
                if len(events) > limit:
                    return None
                heapq.heappush(heap, u)
    return sorted(events)


def _restricted_calendar(d, arrivals, routes, hint, limit, until):
    events = set(arrivals)
    events.update(t for t, r, q in hint)
    events.add(d.H)
    if len(events) > limit:
        return None
    durations = sorted(set(d.duration[r] for r in routes))
    if len(durations) > 6:
        durations = durations[:3] + durations[-2:]
    frontier = sorted(events)
    for level in range(8):
        new = set()
        for t in frontier:
            if time.monotonic() >= until:
                return None
            for dur in durations:
                a = t + dur
                b = t - dur
                if a <= d.H and a not in events:
                    new.add(a)
                if b >= d.times[0] and b not in events:
                    new.add(b)
        if not new:
            break
        spare = limit - len(events)
        if spare <= 0:
            break
        ordered = sorted(new)
        if len(ordered) > spare:
            ordered = [ordered[i * len(ordered) // spare] for i in range(spare)]
        events.update(ordered)
        frontier = ordered
    return sorted(events)


def _cp_model(d, arrivals, routes, calendar, fixed, hint, until,
              optimize=True, full=False):
    if not calendar or not routes or time.monotonic() >= until - 0.15:
        return None, False
    if d.cp_module is None:
        from ortools.sat.python import cp_model
        d.cp_module = cp_model
    cp = d.cp_module
    model = cp.CpModel()
    totals = defaultdict(int)
    for row in arrivals.values():
        for j, n in row.items():
            totals[j] += n
    active = sorted(totals)
    if not active:
        return fixed, False
    rel = sorted(arrivals)
    incidence = {r: tuple(j for j in d.stops[r] if j in totals)
                 for r in routes}
    routes = [r for r in routes if incidence[r]]
    if not routes:
        return None, False
    coverage = {j: [] for j in active}
    for r in routes:
        for j in incidence[r]:
            coverage[j].append(r)
    if any(not coverage[j] for j in active):
        return None, False
    hint_groups = _groups(hint) if hint else {}
    has_hint = bool(hint)
    fixed_delta = defaultdict(int)
    for t, r, board in fixed:
        fixed_delta[t] += 1
        if t + d.duration[r] <= d.H:
            fixed_delta[t + d.duration[r]] -= 1
    event_set = set(calendar)
    fleet_times = sorted(event_set | set(fixed_delta))
    dep = defaultdict(list)
    ret = defaultdict(list)
    xvars = {}
    yvars = {}
    objective = []
    qprev = {j: 0 for j in active}
    released = {j: 0 for j in active}
    hint_remaining = {j: 0 for j in active}
    hint_depart = defaultdict(int)
    hint_return = defaultdict(int)
    rel_index = 0
    x_by_t = defaultdict(list)
    last_t = calendar[-1]
    if rel[-1] > last_t:
        return None, False
    base_t = min(rel)
    total_n = sum(totals.values())
    var_count = 0
    for ti, t in enumerate(calendar):
        if ti % 4 == 0 and time.monotonic() >= until - 0.15:
            return None, False
        new = defaultdict(int)
        while rel_index < len(rel) and rel[rel_index] <= t:
            a = rel[rel_index]
            for j, n in arrivals[a].items():
                new[j] += n
                released[j] += n
                hint_remaining[j] += n
            rel_index += 1
        outgoing = defaultdict(list)
        for ri, r in enumerate(routes):
            if ri % 256 == 255 and time.monotonic() >= until - 0.15:
                return None, False
            valid = [j for j in incidence[r] if released[j]]
            if not valid:
                continue
            available = sum(released[j] for j in valid)
            ub = min(d.M, (available + d.Q - 1) // d.Q)
            if not ub:
                continue
            x = model.new_int_var(0, ub, "")
            xvars[t, r] = x
            dep[t].append(x)
            x_by_t[t].append(x)
            end = t + d.duration[r]
            if end <= d.H:
                k = bisect.bisect_left(fleet_times, end)
                if k < len(fleet_times):
                    ret[fleet_times[k]].append(x)
            quantities = []
            hg = hint_groups.get((t, r), {})
            if has_hint:
                hx = (sum(hg.values()) + d.Q - 1) // d.Q
                model.add_hint(x, hx)
                hint_depart[t] += hx
                if end <= d.H:
                    k = bisect.bisect_left(fleet_times, end)
                    if k < len(fleet_times):
                        hint_return[fleet_times[k]] += hx
            for j in valid:
                bound = min(released[j], ub * d.Q)
                y = model.new_int_var(0, bound, "")
                yvars[t, r, j] = y
                quantities.append(y)
                outgoing[j].append(y)
                if released[j] < d.Q:
                    model.add(y <= released[j] * x)
                if optimize:
                    coef = d.w * (t - base_t) + d.b * (
                        d.ride[r][j] - d.minride[j])
                    if coef:
                        objective.append(coef * y)
                if has_hint:
                    value = hg.get(j, 0)
                    model.add_hint(y, value)
                    hint_remaining[j] -= value
            load = sum(quantities)
            model.add(load <= d.Q * x)
            model.add(load >= x)
            if ub > 1:
                model.add(load >= d.Q * x - (d.Q - 1))
            var_count += len(valid) + 1
            if var_count > 135000:
                return None, False
        for j in active:
            if not released[j]:
                continue
            if not outgoing[j] and not new[j] and t != last_t:
                continue
            expr = qprev[j] + new[j] - sum(outgoing[j])
            if t == last_t:
                model.add(expr == 0)
                qprev[j] = 0
            else:
                q = model.new_int_var(0, released[j], "")
                model.add(q == expr)
                qprev[j] = q
                if has_hint:
                    model.add_hint(q, hint_remaining[j])
    idle = d.M
    h_idle = d.M
    for i, t in enumerate(fleet_times):
        if i % 128 == 0 and time.monotonic() >= until - 0.12:
            return None, False
        f = model.new_int_var(0, d.M, "")
        model.add(f == idle + sum(ret[t]) - sum(dep[t]) - fixed_delta[t])
        idle = f
        if has_hint:
            h_idle += hint_return[t] - hint_depart[t] - fixed_delta[t]
            model.add_hint(f, h_idle)
    if len(xvars) < 20000 and time.monotonic() < until - 0.3:
        cut_times = rel
        if len(cut_times) > 12:
            cut_times = [cut_times[i * (len(cut_times) - 1) // 11]
                         for i in range(12)]
        suffix = 0
        cut_set = set(cut_times)
        for a in reversed(rel):
            suffix += sum(arrivals[a].values())
            if a in cut_set:
                model.add(sum(x for (t, r), x in xvars.items() if t >= a)
                          >= (suffix + d.Q - 1) // d.Q)
        if len(active) <= 30 and len(xvars) * len(active) < 180000:
            for j in active:
                first = min(a for a in rel if j in arrivals[a])
                compatible = set(coverage[j])
                model.add(sum(x for (t, r), x in xvars.items()
                              if t >= first and r in compatible)
                          >= (totals[j] + d.Q - 1) // d.Q)
    if optimize:
        obj = sum(objective)
        if has_hint:
            upper = sum(
                n * (d.w * (t - base_t) +
                     d.b * (d.ride[r][j] - d.minride[j]))
                for t, r, board in hint for j, n in board.items())
            model.add(obj <= upper)
        model.minimize(obj)
    remaining = until - time.monotonic()
    if remaining < 0.12:
        return None, False
    solver = cp.CpSolver()
    solver.parameters.num_workers = 2
    solver.parameters.random_seed = 192019
    solver.parameters.max_time_in_seconds = max(0.01, remaining - 0.08)
    solver.parameters.log_search_progress = False
    if not optimize:
        solver.parameters.stop_after_first_solution = True
    if has_hint and len(xvars) > 8000:
        solver.parameters.cp_model_presolve = False
    status = solver.solve(model)
    if status not in (cp.FEASIBLE, cp.OPTIMAL):
        return None, False
    result = {}
    for (t, r, j), y in yvars.items():
        n = int(solver.value(y))
        if n:
            result.setdefault((t, r), {})[j] = n
    slots = _partition(d, result)
    slots.extend(fixed)
    return slots, bool(full and optimize and status == cp.OPTIMAL)


def _full_search(d, until, feasibility=False):
    if not d.active or time.monotonic() >= until - 0.4:
        return False
    per_event = len(d.usable) + d.E + len(d.active) + 1
    cap = (70000 if not feasibility else 95000) // max(1, per_event)
    cap = min(4500, cap)
    if cap < len(d.times):
        return False
    cal = _calendar(d.times, (d.duration[r] for r in d.usable),
                    d.times[0], d.H, cap, until - 0.2)
    exact = cal is not None
    hint = d.best_slots or []
    if cal is None:
        cal = _restricted_calendar(d, d.arr, d.usable, hint, cap, until - 0.2)
    if not cal:
        return False
    if hint and not all(t in set(cal) for t in set(t for t, r, q in hint)):
        merged = sorted(set(cal) | {t for t, r, q in hint})
        if len(merged) <= cap + 500:
            cal = merged
        else:
            hint = []
    slots, optimal = _cp_model(d, d.arr, d.usable, cal, [], hint, until,
                               optimize=not feasibility, full=exact)
    if slots is not None:
        value = _cost(d, slots)
        _polish(d, slots)
        return optimal and d.best is not None and d.best["objective_value"] <= value
    return False


def _local_search(d, until, iteration):
    slots = d.best_slots
    if not slots or time.monotonic() >= until - 0.25:
        return False
    n = len(slots)
    rng = d.rng
    width = min(n, (8, 14, 22, 32, 12, 18)[iteration % 6])
    if n <= width:
        start = 0
    elif iteration % 3 == 0:
        index = rng.randrange(n)
        start = min(n - width, max(0, index - width // 2))
    elif iteration % 3 == 1:
        start = (iteration * max(1, width // 2)) % (n - width + 1)
    else:
        latest, _ = _fifo_chunks(d, slots)
        sample = rng.sample(range(n), min(60, n))
        center = max(sample, key=lambda i: (
            (slots[i][0] - latest[i]) * d.w * sum(slots[i][2].values())
            + sum(q * d.b * (d.ride[slots[i][1]][j] - d.minride[j])
                  for j, q in slots[i][2].items())))
        start = min(n - width, max(0, center - width // 2))
    chosen = set(range(start, start + width))
    hint = slots[start:start + width]
    fixed = slots[:start] + slots[start + width:]
    _, residual = _fifo_chunks(d, slots, chosen)
    if not residual:
        return False
    active = sorted({j for row in residual.values() for j in row})
    lo = max(min(residual), hint[0][0] - 2 * d.dmax)
    hi = min(d.H, hint[-1][0] + d.dmax)
    if hi < lo:
        return False
    required = {t for t, r, q in hint}
    for t, r, q in fixed:
        u = t + d.duration[r]
        if lo <= u <= hi:
            required.add(u)
    rset = {r for t, r, q in hint}
    for j in active:
        candidates = d.by[j]
        if len(candidates) <= 14:
            rset.update(candidates)
        else:
            rset.update(candidates[:5])
            rset.update(sorted(candidates, key=lambda r: (
                d.ride[r][j], d.duration[r], r))[:4])
            rset.update(rng.sample(candidates, 4))
    routes = sorted(rset)
    aset = set(active)
    incidence = sum(1 + sum(j in aset for j in d.stops[r]) for r in routes)
    cap = min(300, max(12, 11500 // max(1, incidence + len(active))))
    cal = _calendar(residual, (d.duration[r] for r in routes),
                    lo, hi, cap, until - 0.15, required)
    if cal is None:
        base = set(required)
        base.update(t for t in residual if lo <= t <= hi)
        base.update((lo, hi))
        if len(base) > max(cap, 80):
            return False
        candidates = set()
        durations = sorted(set(d.duration[r] for r in routes))[:8]
        for t in sorted(base):
            for dur in durations:
                if t + dur <= hi:
                    candidates.add(t + dur)
                if t - dur >= lo:
                    candidates.add(t - dur)
        extras = sorted(candidates - base)
        spare = max(0, cap - len(base))
        if len(extras) > spare:
            extras = rng.sample(extras, spare)
        cal = sorted(base | set(extras))
    old = d.best["objective_value"]
    result, _ = _cp_model(d, residual, routes, cal, fixed, hint,
                          until, optimize=True, full=False)
    if result is not None:
        _polish(d, result)
    return d.best["objective_value"] < old


def _slot_move(d, until):
    if not d.best_slots or time.monotonic() >= until - 0.3:
        return False
    slots = d.best_slots
    if len(slots) > 4000:
        return False
    rng = d.rng
    candidate = list(slots)
    idx = rng.randrange(len(candidate))
    t, r, board = candidate[idx]
    anchor = min(board, key=lambda j: (len(d.by[j]), j))
    alternatives = _candidate_routes(d, anchor, 50, True)
    alternatives = [rr for rr in alternatives if rr != r]
    if not alternatives:
        return False
    rr = rng.choice(alternatives)
    candidate[idx] = (t, rr, board)
    ordered = sorted(candidate, key=lambda x: (x[0], x[1]))
    heap = []
    for a, route, q in ordered:
        while heap and heap[0] <= a:
            heapq.heappop(heap)
        if len(heap) >= d.M:
            return False
        heapq.heappush(heap, a + d.duration[route])
    old = d.best["objective_value"]
    reassigned = _flow_improve(d, candidate, until)
    if reassigned is not None:
        _polish(d, reassigned)
    return d.best["objective_value"] < old


def _run(d, start):
    if not d.N:
        _offer(d, [])
        return
    if not d.fleet or any(not d.by[j] for j in d.active):
        return
    budget = max(0.0, d.deadline - start)
    init_end = min(d.deadline - 0.4, start + min(3.1, 0.14 * budget))
    modes = [(False, 0), (True, 0), (False, 1), (True, 1),
             (False, 2), (True, 2), (False, 3), (True, 3)]
    for i in range(32):
        now = time.monotonic()
        if now >= init_end:
            break
        if d.best is not None and d.best["objective_value"] == d.lower:
            return
        forward, mode = modes[i] if i < len(modes) else (i % 2 == 1, i)
        try:
            if forward:
                slots = _forward(d, mode, init_end)
            else:
                slots = _backward(d, mode, init_end)
            if slots is not None:
                _polish(d, slots, 2)
        except Exception:
            continue
    if d.best is None and time.monotonic() < d.deadline - 0.8:
        try:
            now = time.monotonic()
            _full_search(d, min(d.deadline - 0.4,
                                now + min(12.0, 0.36 * (d.deadline - now))),
                         feasibility=True)
        except Exception:
            pass
    if d.best is not None:
        try:
            _flow_rounds(d, min(d.deadline - 0.35, time.monotonic() + 2.3))
        except Exception:
            pass
    if d.best is not None and d.best["objective_value"] == d.lower:
        return
    now = time.monotonic()
    if now < d.deadline - 0.8:
        try:
            remaining = d.deadline - now
            scale = (d.H - d.times[0] + 1) * (d.E + len(d.usable))
            fraction = 0.82 if scale <= 15000 else 0.58
            if d.best is None:
                fraction = 0.72
            if _full_search(d, min(d.deadline - 0.35,
                                   now + fraction * remaining)):
                return
        except Exception:
            pass
    iteration = 0
    stale = 0
    while time.monotonic() < d.deadline - 0.45:
        if d.best is not None and d.best["objective_value"] == d.lower:
            return
        now = time.monotonic()
        before = d.best["objective_value"] if d.best is not None else None
        iteration += 1
        try:
            if d.best is None:
                end = min(d.deadline - 0.25, now + 1.0)
                if iteration % 2:
                    candidate = _backward(d, 4 + iteration, end)
                else:
                    candidate = _forward(d, 4 + iteration, end)
                _polish(d, candidate)
                if iteration % 12 == 0 and d.best is None:
                    _full_search(d, min(d.deadline - 0.25,
                                        time.monotonic() + 4.0), True)
            elif iteration % 7 == 0:
                end = min(d.deadline - 0.25, now + 0.9)
                candidate = (_forward(d, 4 + iteration, end)
                             if iteration % 2 else
                             _backward(d, 4 + iteration, end))
                _polish(d, candidate)
            elif iteration % 5 == 0:
                _slot_move(d, min(d.deadline - 0.25, now + 1.0))
            else:
                window = (0.75, 1.15, 1.65, 2.25)[iteration % 4]
                _local_search(d, min(d.deadline - 0.25, now + window), iteration)
        except Exception:
            pass
        after = d.best["objective_value"] if d.best is not None else None
        if after is not None and (before is None or after < before):
            stale = 0
            try:
                _flow_rounds(d, min(d.deadline - 0.25,
                                    time.monotonic() + 1.2), 2)
            except Exception:
                pass
        else:
            stale += 1
        if stale >= 32 and d.best is not None:
            if time.monotonic() < d.deadline - 1.0:
                try:
                    if _full_search(d, min(d.deadline - 0.25,
                                          time.monotonic() + 5.0)):
                        return
                except Exception:
                    pass
            stale = 0
        if iteration >= 350 and d.best is not None:
            break
        if iteration >= 2000:
            break
# EVOLVE-BLOCK-END


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)
    fallback = {"objective_value": 0, "trips": []}
    d = None
    try:
        d = _Data(instance, deadline)
        if not d.N:
            return fallback
        _run(d, start)
    except Exception:
        pass
    if d is not None and d.best is not None:
        try:
            cost = _validate(instance, d.best["trips"])
            if cost is not None:
                return {"objective_value": cost, "trips": d.best["trips"]}
        except Exception:
            pass
        return d.best
    return fallback


if __name__ == "__main__":
    import argparse as _argparse
    import json as _json

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable")

    _parser = _argparse.ArgumentParser()
    for _name in ("--problem", "--instance", "--output", "--time-limit"):
        _parser.add_argument(_name, required=True)
    _args = _parser.parse_args()
    with open(_args.instance) as _file:
        _instance = _json.load(_file)
    _solution = solve(_instance, int(_args.time_limit))
    with open(_args.output, "w") as _file:
        _json.dump(_solution, _file, default=_plain, allow_nan=False)
