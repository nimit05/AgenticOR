def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import math
import time
import random
import heapq
from functools import lru_cache


class _StopSearch(Exception):
    pass


class _DistanceRow:
    __slots__ = ("x", "y", "i")

    def __init__(self, x, y, i):
        self.x = x
        self.y = y
        self.i = i

    def __getitem__(self, j):
        i = self.i
        return math.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j])


class _Problem:
    def __init__(self, instance, deadline):
        self.deadline = deadline
        self.n = int(instance["num_users"])
        self.m = int(instance["num_vehicles"])
        self.size = int(instance["num_nodes"])
        self.end = 2 * self.n + 1
        self.Q = int(instance["vehicle_capacity"])
        self.L = float(instance["maximum_ride_time"])
        self.H = float(instance["maximum_route_duration"])

        size = self.size
        self.x = [0.0] * size
        self.y = [0.0] * size
        self.e = [0.0] * size
        self.l = [0.0] * size
        self.h = [0.0] * size
        self.q = [0] * size
        self.pair = [-1] * size
        self.uid = [None] * size
        self.pick = [False] * size
        self.owner = [-1] * size
        self.P = []

        for count, node in enumerate(instance["nodes"]):
            if count % 1024 == 0:
                self.check()
            i = int(node["node_id"])
            self.x[i] = float(node["x"])
            self.y[i] = float(node["y"])
            self.e[i] = float(node["earliest_time"])
            self.l[i] = float(node["latest_time"])
            self.h[i] = float(node["service_duration"])
            self.q[i] = int(node["load"])
            kind = node["node_type"]
            if kind == "pickup" or kind == "dropoff":
                self.pair[i] = int(node["paired_node"])
                self.uid[i] = int(node["user_id"])
                if kind == "pickup":
                    self.P.append(i)
                    self.pick[i] = True

        self.P.sort()
        for p in self.P:
            self.owner[p] = p
            self.owner[self.pair[p]] = p

        self.empty = (0, self.end)
        self.D = []
        x, y = self.x, self.y
        if size <= 1900:
            hypot = math.hypot
            for i in range(size):
                if i % 16 == 0:
                    self.check()
                xi, yi = x[i], y[i]
                self.D.append([
                    hypot(xi - xj, yi - yj) for xj, yj in zip(x, y)
                ])
        else:
            for i in range(size):
                if i % 1024 == 0:
                    self.check()
                self.D.append(_DistanceRow(x, y, i))

        self.direct = [0.0] * size
        for p in self.P:
            self.direct[p] = self.D[p][self.pair[p]]

        self.best_solution = None
        self.best_routes = None
        self.best_cost = math.inf

    def check(self):
        if time.monotonic() >= self.deadline:
            raise _StopSearch()

    def distance(self, i, j):
        return math.hypot(self.x[i] - self.x[j], self.y[i] - self.y[j])


# A small tolerance accounts for floating-point propagation and decimal
# truncation in supplied windows. It is below the published checker tolerance.
_TIME_EPS = 2.0e-6
_RELAX_EPS = 1.0e-10


def _schedule(a, route):
    """Least feasible time labels for a fixed, paired route."""
    r = len(route)
    if r < 2 or route[0] != 0 or route[-1] != a.end:
        return None

    e, l, h, q = a.e, a.l, a.h, a.q
    D, pair, pick = a.D, a.pair, a.pick
    Q, L, H = a.Q, a.L, a.H
    times = [e[v] for v in route]
    upper = [l[v] + _TIME_EPS for v in route]
    forward = [0.0] * r
    active = {}
    backward = []
    load = 0
    previous = 0

    for j in range(1, r):
        if j % 512 == 0:
            a.check()
        v = route[j]
        forward[j] = h[previous] + D[previous][v]
        previous = v
        if j == r - 1:
            break
        if v <= 0 or v >= a.end:
            return None
        load += q[v]
        if load < 0 or load > Q:
            return None
        if q[v] < 0 and load > Q + q[v]:
            return None
        if pick[v]:
            if v in active:
                return None
            active[v] = j
        else:
            p = pair[v]
            pos = active.pop(p, None)
            if pos is None:
                return None
            backward.append((j, pos, h[p] + L))

    if load != 0 or active:
        return None
    backward.append((r - 1, 0, H))

    # Forward-chain edges imply the direct pickup-to-delivery lower bound
    # by the triangle inequality and nonnegative intermediate service times.
    # One pass relaxes all chain edges and then all reverse upper-bound edges.
    for iteration in range(r):
        if iteration and iteration % 16 == 0:
            a.check()
        if times[0] > upper[0]:
            return None
        last = times[0]
        for j in range(1, r):
            bound = last + forward[j]
            if bound > times[j]:
                times[j] = bound
            last = times[j]
            if last > upper[j]:
                return None

        changed = False
        for j, i, length in backward:
            bound = times[j] - length
            if bound > times[i] + _RELAX_EPS:
                if bound > upper[i]:
                    return None
                times[i] = bound
                changed = True
        if not changed:
            return tuple(times)

    # An improving label after r complete passes indicates a positive cycle.
    return None


def _reconstruct(a, routes):
    if len(routes) != a.m:
        return None
    out_routes = {}
    service = {}
    rides = {}
    costs = []
    for k, route in enumerate(routes):
        if k % 32 == 0:
            a.check()
        times = _schedule(a, route)
        if times is None:
            return None
        out_routes[str(k)] = list(route)
        service["depot_start_" + str(k)] = float(times[0])
        service["depot_end_" + str(k)] = float(times[-1])
        for j in range(1, len(route) - 1):
            service[str(route[j])] = float(times[j])
        for i, j in zip(route, route[1:]):
            costs.append(a.distance(i, j))

    for p in a.P:
        d = a.pair[p]
        if str(p) not in service or str(d) not in service:
            return None
        rides[str(a.uid[p])] = float(
            service[str(d)] - service[str(p)] - a.h[p]
        )

    return {
        "objective_value": float(math.fsum(costs)),
        "routes": out_routes,
        "service_times": service,
        "ride_times": rides,
    }


def _validate(a, solution):
    """Independent validation of the actual output witness."""
    if not isinstance(solution, dict):
        return False
    if set(solution) != {
        "objective_value", "routes", "service_times", "ride_times"
    }:
        return False
    routes = solution["routes"]
    service = solution["service_times"]
    rides = solution["ride_times"]
    if not isinstance(routes, dict) or not isinstance(service, dict):
        return False
    if not isinstance(rides, dict):
        return False
    if set(routes) != {str(k) for k in range(a.m)}:
        return False
    expected_service = {str(i) for i in range(1, a.end)}
    for k in range(a.m):
        expected_service.add("depot_start_" + str(k))
        expected_service.add("depot_end_" + str(k))
    if set(service) != expected_service:
        return False
    if set(rides) != {str(a.uid[p]) for p in a.P}:
        return False

    tol = 8.0e-6
    seen = set()
    arcs_cost = []
    for k in range(a.m):
        if k % 32 == 0:
            a.check()
        route = routes[str(k)]
        if not isinstance(route, list) or len(route) < 2:
            return False
        if route[0] != 0 or route[-1] != a.end:
            return False

        start = service["depot_start_" + str(k)]
        finish = service["depot_end_" + str(k)]
        if not math.isfinite(start) or not math.isfinite(finish):
            return False
        if finish - start > a.H + tol:
            return False

        active = set()
        previous = None
        previous_time = 0.0
        load = 0
        for j, v in enumerate(route):
            if j % 1024 == 0 and j:
                a.check()
            if type(v) is not int or v < 0 or v >= a.size:
                return False
            if j == 0:
                t = start
            elif j == len(route) - 1:
                t = finish
            else:
                if v == 0 or v == a.end or v in seen:
                    return False
                seen.add(v)
                t = service[str(v)]
                if a.pick[v]:
                    active.add(v)
                else:
                    p = a.pair[v]
                    if p not in active or a.pair[p] != v:
                        return False
                    active.remove(p)
                    ride = t - service[str(p)] - a.h[p]
                    reported = rides[str(a.uid[p])]
                    if not math.isfinite(reported) or abs(ride - reported) > tol:
                        return False
                    if ride < -tol or ride < a.distance(p, v) - tol:
                        return False
                    if ride > a.L + tol:
                        return False

            if not math.isfinite(t):
                return False
            if t < a.e[v] - tol or t > a.l[v] + tol:
                return False
            if previous is not None:
                if previous == v:
                    return False
                distance = a.distance(previous, v)
                arcs_cost.append(distance)
                if t + tol < previous_time + a.h[previous] + distance:
                    return False
            previous_load = load
            load += a.q[v]
            if load < previous_load + a.q[v]:
                return False
            if load < max(0, a.q[v]) or load > min(a.Q, a.Q + a.q[v]):
                return False
            previous = v
            previous_time = t

        if active or load != 0:
            return False

    if len(seen) != 2 * a.n:
        return False
    if seen != set(range(1, a.end)):
        return False
    value = solution["objective_value"]
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return False
    recomputed = math.fsum(arcs_cost)
    if not math.isfinite(value) or not math.isfinite(recomputed):
        return False
    if abs(value - recomputed) > 1.0e-8 * max(1.0, recomputed):
        return False
    solution["objective_value"] = float(recomputed)
    return True


def _save(a, routes):
    try:
        a.check()
        candidate = _reconstruct(a, routes)
        if candidate is None or not _validate(a, candidate):
            return False
        value = candidate["objective_value"]
        if value < a.best_cost - 1.0e-9:
            a.best_solution = candidate
            a.best_cost = value
            a.best_routes = tuple(tuple(r) for r in routes)
            return True
    except _StopSearch:
        raise
    except Exception:
        return False
    return False


# EVOLVE-BLOCK-START
class _Search:
    def __init__(self, a):
        self.a = a
        self.rng = random.Random(6381927)
        self.P = a.P
        self.n = a.n
        self.m = a.m
        self.empty = a.empty
        self.scale = max(
            1.0,
            math.fsum(a.direct[p] for p in a.P) / max(1, a.n)
        )
        self.center = [0.0] * a.size
        self.width = [0.0] * a.size
        self.difficulty = [0.0] * a.size
        self.penalty = [0] * a.size
        self.singleton = {}
        self.neighbors = {}
        self.calls = 0

        for i, p in enumerate(a.P):
            if i % 128 == 0:
                a.check()
            d = a.pair[p]
            lo = max(a.e[p], a.e[d] - a.h[p] - a.L)
            hi = min(a.l[p], a.l[d] - a.h[p] - a.direct[p])
            self.center[p] = (lo + hi + a.h[p] + a.direct[p]) * 0.5
            self.width[p] = max(0.0, hi - lo)
            ride_slack = max(0.0, a.L - a.direct[p])
            self.difficulty[p] = (
                1.8 * a.q[p] / max(1, a.Q)
                + self.scale / (self.scale + self.width[p])
                + 1.1 * self.scale / (self.scale + ride_slack)
                + 0.2 * a.direct[p] / self.scale
            )
            self.singleton[p] = (0, p, d, a.end)

        # Immutable route tuples serve as route version identifiers.
        # These limits bound retained route data and insertion metadata.
        typical = max(4, 2 * a.n // max(1, a.m) + 2)
        profile_limit = max(180, min(12000, 220000 // typical))
        move_limit = max(1200, min(110000, 1900000 // typical))
        self.profile = lru_cache(maxsize=profile_limit)(self._profile)
        self.move = lru_cache(maxsize=move_limit)(self._best_move)
        self.cost = lru_cache(maxsize=profile_limit * 2)(self._cost)
        self.removed = lru_cache(maxsize=profile_limit * 2)(self._remove_one)

        self.operator_weights = [1.0] * 7
        self.operator_uses = [0] * 7
        self.operator_scores = [0.0] * 7

    def _cost(self, route):
        D = self.a.D
        return sum(D[route[i - 1]][route[i]] for i in range(1, len(route)))

    def total(self, routes):
        return math.fsum(self.cost(r) for r in routes)

    def _profile(self, route):
        a = self.a
        times = _schedule(a, route)
        if times is None:
            return None
        r = len(route)
        loads = [0] * r
        latest = [a.l[v] for v in route]
        for i in range(1, r):
            loads[i] = loads[i - 1] + a.q[route[i]]
        for i in range(r - 2, -1, -1):
            v, w = route[i], route[i + 1]
            upper = latest[i + 1] - a.h[v] - a.D[v][w]
            if upper < latest[i]:
                latest[i] = upper
        return times, tuple(latest), tuple(loads)

    def _remove_one(self, route, p):
        d = self.a.pair[p]
        return tuple(v for v in route if v != p and v != d)

    def remove_set(self, routes, requests):
        if not requests:
            return list(routes)
        a = self.a
        owner = a.owner
        removed = set(requests)
        out = []
        for k, route in enumerate(routes):
            if k % 128 == 0:
                a.check()
            if len(route) == 2:
                out.append(route)
                continue
            new = tuple(v for v in route if owner[v] not in removed)
            out.append(route if len(new) == len(route) else new)
        return out

    def insert(self, route, p, move):
        _, i, j = move
        d = self.a.pair[p]
        return route[:i] + (p,) + route[i:j] + (d,) + route[j:]

    def _positions(self, route, p):
        """Generate necessary-filter survivors, indexed by two original gaps."""
        a = self.a
        profile = self.profile(route)
        if profile is None:
            return []
        earliest, latest, loads = profile
        D, h, e, l = a.D, a.h, a.e, a.l
        d = a.pair[p]
        demand = a.q[p]
        capacity = a.Q - demand
        hp, hd = h[p], h[d]
        direct = a.direct[p]
        L = a.L
        eps = _TIME_EPS
        lp, ld = l[p] + eps, l[d] + eps
        ep, ed = e[p], e[d]
        r = len(route)
        candidates = []
        large = r > 180
        cap = 1800
        dp, dd = D[p], D[d]

        for i in range(1, r):
            if i % 64 == 0:
                a.check()
            u, v = route[i - 1], route[i]
            if loads[i - 1] > capacity:
                continue
            arrival_p = earliest[i - 1] + h[u] + dp[u]
            if arrival_p > lp:
                continue
            tp = max(ep, arrival_p)
            after_p = tp + hp
            if after_p + direct > ld:
                continue
            old_arc = D[u][v]
            delta_p = dp[u] + dp[v] - old_arc

            # Adjacent pickup/dropoff in the same gap.
            td = max(ed, after_p + direct)
            if td <= ld and td + hd + dd[v] <= latest[i] + eps:
                delta = dp[u] + direct + dd[v] - old_arc
                candidates.append((delta, i, i))

            if i >= r - 1:
                continue
            arrival = after_p + dp[v]
            if arrival > latest[i] + eps:
                continue
            elapsed = dp[v]
            current_time = arrival

            for j in range(i + 1, r):
                if large and j % 128 == 0:
                    a.check()
                prev, nxt = route[j - 1], route[j]
                if loads[j - 1] > capacity:
                    break
                if current_time < e[prev]:
                    current_time = e[prev]
                if current_time > l[prev] + eps:
                    break
                current_time += h[prev]
                elapsed += h[prev]
                if elapsed > L + eps or current_time > ld:
                    break
                to_drop = dd[prev]
                if elapsed + to_drop <= L + eps:
                    td = max(ed, current_time + to_drop)
                    if td <= ld and td + hd + dd[nxt] <= latest[j] + eps:
                        delta = delta_p + to_drop + dd[nxt] - D[prev][nxt]
                        candidates.append((delta, i, j))
                travel = D[prev][nxt]
                elapsed += travel
                current_time += travel
                if current_time > latest[j] + eps:
                    break
                if large and len(candidates) > 2 * cap:
                    candidates = heapq.nsmallest(cap, candidates)

        candidates.sort()
        return candidates

    def _best_move(self, route, p):
        self.calls += 1
        if self.calls % 64 == 0:
            self.a.check()
        if route == self.empty:
            singleton = self.singleton[p]
            if self.profile(singleton) is None:
                return None
            return (self.cost(singleton) - self.cost(route), 1, 1)
        candidates = self._positions(route, p)
        for index, move in enumerate(candidates):
            if index % 32 == 0:
                self.a.check()
            candidate = self.insert(route, p, move)
            if _schedule(self.a, candidate) is not None:
                return move

        # For unusually long routes the first pass caps the candidate pool.
        # A complete time-bounded scan retains a recovery path.
        if len(route) > 180 and len(candidates) >= 1800:
            return self._long_route_fallback(route, p)
        return None

    def _long_route_fallback(self, route, p):
        a = self.a
        D = a.D
        d = a.pair[p]
        best = None
        profile = self.profile(route)
        if profile is None:
            return None
        times, latest, loads = profile
        for i in range(1, len(route)):
            a.check()
            u = route[i - 1]
            if times[i - 1] + a.h[u] + D[u][p] > a.l[p] + _TIME_EPS:
                continue
            for j in range(i, len(route)):
                if j % 64 == 0:
                    a.check()
                if loads[j - 1] + a.q[p] > a.Q:
                    break
                v = route[j]
                if a.e[d] + a.h[d] + D[d][v] > latest[j] + _TIME_EPS:
                    continue
                if i == j:
                    delta = D[u][p] + D[p][d] + D[d][v] - D[u][v]
                else:
                    w, z = route[i], route[j - 1]
                    delta = (
                        D[u][p] + D[p][w] - D[u][w]
                        + D[z][d] + D[d][v] - D[z][v]
                    )
                if best is not None and delta >= best[0]:
                    continue
                move = (delta, i, j)
                if _schedule(a, self.insert(route, p, move)) is not None:
                    best = move
        return best

    def alternative(self, route, p, best, strength):
        if len(route) <= 2 or strength <= 0.0:
            return best
        threshold = best[0] + strength * self.scale
        possibilities = [best]
        for idx, move in enumerate(self._positions(route, p)):
            if idx % 32 == 0:
                self.a.check()
            if move[0] > threshold or len(possibilities) >= 5:
                break
            if move[1:] == best[1:]:
                continue
            if _schedule(self.a, self.insert(route, p, move)) is not None:
                possibilities.append(move)
        if len(possibilities) == 1:
            return best
        return self.rng.choice(possibilities)

    def related(self, p, q, mode=0):
        a = self.a
        d1, d2 = a.pair[p], a.pair[q]
        dt = abs(self.center[p] - self.center[q])
        spatial = a.D[p][q] + a.D[d1][d2]
        if mode == 1:
            return dt + 0.15 * spatial
        if mode == 2:
            return spatial + 0.1 * dt
        return 0.7 * dt + spatial + 0.4 * self.scale * abs(a.q[p] - a.q[q])

    def near(self, p):
        cached = self.neighbors.get(p)
        if cached is not None:
            return cached
        self.a.check()
        limit = min(50, self.n - 1)
        ranked = []
        for i, q in enumerate(self.P):
            if i % 512 == 0:
                self.a.check()
            if p != q:
                ranked.append((self.related(p, q), q))
        result = tuple(q for _, q in heapq.nsmallest(limit, ranked))
        if len(self.neighbors) < 3000:
            self.neighbors[p] = result
        return result

    def route_order(self, routes, p, restricted):
        if not restricted or len(routes) <= 12:
            return list(range(len(routes)))
        a = self.a
        center = self.center[p]
        scores = []
        empty = None
        for k, r in enumerate(routes):
            if k % 128 == 0:
                a.check()
            if len(r) <= 2:
                if empty is None:
                    empty = k
                continue
            score = math.inf
            for v in r[1:-1]:
                if a.pick[v]:
                    s = (
                        0.65 * abs(center - self.center[v])
                        + a.D[p][v]
                        + 0.5 * a.D[a.pair[p]][a.pair[v]]
                    )
                    if s < score:
                        score = s
            scores.append((score + 0.025 * self.scale * len(r), k))
        result = [k for _, k in heapq.nsmallest(10, scores)]
        if empty is not None:
            result.append(empty)
        return result

    def choices(self, routes, p, restricted=False, balance=0.0):
        a = self.a
        order = self.route_order(routes, p, restricted)
        checked = set()
        results = []
        first_empty = None
        second_empty = None

        def inspect(k):
            nonlocal first_empty, second_empty
            route = routes[k]
            checked.add(k)
            if route == self.empty:
                if first_empty is not None:
                    if second_empty is None:
                        second_empty = k
                    return
                first_empty = k
            move = self.move(route, p)
            if move is None:
                return
            score = move[0]
            if balance:
                score += balance * self.scale * (
                    (len(route) - 2) / max(2.0, 2.0 * self.n / max(1, self.m))
                )
                if len(route) > 2:
                    profile = self.profile(route)
                    if profile is not None:
                        times, latest, _ = profile
                        pos = move[1]
                        slack = max(0.0, latest[pos] - times[pos])
                        score += balance * self.scale / (1.0 + slack / self.scale)
            results.append((score, k, move))

        for k in order:
            inspect(k)
        if restricted and len(results) < 2 and len(checked) < len(routes):
            for k in range(len(routes)):
                if k not in checked:
                    inspect(k)
        if first_empty is not None:
            if second_empty is None:
                for k, r in enumerate(routes):
                    if k != first_empty and r == self.empty:
                        second_empty = k
                        break
            if second_empty is not None:
                for score, k, move in results:
                    if k == first_empty:
                        results.append((score, second_empty, move))
                        break
        results.sort(key=lambda x: (x[0], x[1]))
        return results

    def repair(self, base, pending, mode=0, noise=0.0, balance=0.0,
               force=None, construction=False):
        """Insert whole requests; leave only genuinely blocked requests pending."""
        routes = list(base)
        a, rng = self.a, self.rng
        work = list(dict.fromkeys(pending))
        if not work:
            return routes, []

        priority = {}
        for p in work:
            priority[p] = (
                self.difficulty[p]
                + 0.18 * min(12, self.penalty[p])
                + rng.random() * (0.45 if noise else 0.015)
            )

        if construction:
            if mode == 3:
                work.sort(key=lambda p: (self.center[p], -priority[p]))
            elif mode == 4:
                work.sort(key=lambda p: (-self.center[p], -priority[p]))
            else:
                work.sort(key=lambda p: (-priority[p], self.width[p], p))
        elif noise:
            rng.shuffle(work)
        if force is not None and force in work:
            work.remove(force)
            work.insert(0, force)

        blocked = []
        while work:
            a.check()
            if force is not None and force in work:
                subset = [force]
                force = None
            elif mode in (2, 3, 4):
                subset = work[:1]
            elif len(work) <= 22 or (self.n <= 80 and construction):
                subset = work
            else:
                width = 12 if self.n < 500 else 7
                subset = work[:width]

            selected = None
            best_rank = None
            failures = []
            restricted = self.m > 14 and (len(work) > 4 or self.m > 40)

            for ix, p in enumerate(subset):
                if ix % 8 == 0:
                    a.check()
                choices = self.choices(routes, p, restricted, balance)
                if not choices:
                    failures.append(p)
                    continue
                c0 = choices[0][0]
                if len(choices) == 1:
                    regret = 5.0 * self.scale + 0.1 * c0
                else:
                    regret = choices[1][0] - c0
                    if mode == 0:
                        if len(choices) > 2:
                            regret += 0.45 * (choices[2][0] - c0)
                        else:
                            regret += 0.5 * self.scale
                if mode == 1:
                    regret = -c0
                elif mode in (2, 3, 4):
                    regret = 0.0
                value = (
                    regret
                    + 0.13 * self.scale * priority[p]
                    + noise * self.scale * (rng.random() - 0.5)
                )
                rank = (value, -c0, -p)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    selected = (p, choices)

            if failures:
                failed = set(failures)
                blocked.extend(failures)
                work = [p for p in work if p not in failed]

            if selected is None:
                if not failures:
                    blocked.extend(work)
                    break
                continue

            p, options = selected
            option = options[0]
            if noise and len(options) > 1 and rng.random() < min(0.28, noise):
                ceiling = options[0][0] + self.scale * (0.25 + 1.4 * noise)
                eligible = [v for v in options[:4] if v[0] <= ceiling]
                option = rng.choice(eligible)
            _, k, move = option
            if noise and rng.random() < 0.45 * noise:
                move = self.alternative(routes[k], p, move, 0.7 + noise)
            routes[k] = self.insert(routes[k], p, move)
            work.remove(p)

        return routes, blocked

    def initialize(self):
        a = self.a
        a.check()
        base = [self.empty] * self.m
        if self.profile(self.empty) is None:
            return base, list(self.P)
        for i, p in enumerate(self.P):
            if i % 32 == 0:
                a.check()
            if self.profile(self.singleton[p]) is None:
                self.penalty[p] += 20

        if self.n <= self.m:
            trivial = list(base)
            for k, p in enumerate(self.P):
                trivial[k] = self.singleton[p]
            _save(a, trivial)

        mode = 0 if self.n <= 550 else 2
        routes, blocked = self.repair(
            base, self.P, mode=mode, balance=0.17, construction=True
        )
        if not blocked:
            _save(a, routes)
            return routes, []
        return routes, blocked

    def assignment(self, routes):
        result = {}
        pick = self.a.pick
        for k, route in enumerate(routes):
            for v in route:
                if pick[v]:
                    result[v] = k
        return result

    def ejection(self, routes, blocked, depth=2):
        """Replace one or two low-penalty passengers by a blocked passenger."""
        if not blocked:
            return None
        a, rng = self.a, self.rng
        p = max(blocked, key=lambda x: (self.penalty[x] + rng.random(), -x))
        self.penalty[p] += 1
        direct = self.choices(routes, p, False)
        if direct:
            _, k, mv = direct[0]
            trial = list(routes)
            trial[k] = self.insert(trial[k], p, mv)
            return trial, [v for v in blocked if v != p]

        ranked = []
        for k, route in enumerate(routes):
            if k % 16 == 0:
                a.check()
            for v in route[1:-1]:
                if a.pick[v]:
                    rank = (
                        self.related(p, v, 1)
                        + 0.6 * self.scale * self.penalty[v]
                        + rng.random() * 0.5 * self.scale
                    )
                    ranked.append((rank, k, v))
        ranked.sort()
        best = None
        best_score = math.inf
        for idx, (_, k, q) in enumerate(ranked):
            if idx % 8 == 0:
                a.check()
            if idx >= 45 and best is not None:
                break
            r = self.removed(routes[k], q)
            mv = self.move(r, p)
            if mv is None:
                continue
            change = self.cost(r) + mv[0] - self.cost(routes[k])
            score = (
                self.penalty[q] * 1.8 * self.scale
                + change
                + rng.random() * self.scale * 0.8
            )
            if score < best_score:
                best_score = score
                best = (k, self.insert(r, p, mv), [q])
        if best is None and depth >= 2:
            attempted = set()
            for _, k, q in ranked[:min(len(ranked), 30)]:
                a.check()
                r = self.removed(routes[k], q)
                others = [v for v in r[1:-1] if a.pick[v]]
                others.sort(key=lambda v: (
                    self.related(p, v, 1) + self.scale * self.penalty[v]
                ))
                for v in others[:10]:
                    key = (k, min(q, v), max(q, v))
                    if key in attempted:
                        continue
                    attempted.add(key)
                    rr = self.removed(r, v)
                    mv = self.move(rr, p)
                    if mv is None:
                        continue
                    score = (
                        (self.penalty[q] + self.penalty[v]) * self.scale
                        + self.cost(rr) + mv[0] - self.cost(routes[k])
                        + rng.random() * self.scale
                    )
                    if score < best_score:
                        best_score = score
                        best = (k, self.insert(rr, p, mv), [q, v])
                if best is not None and len(attempted) >= 50:
                    break
        if best is None:
            return None
        k, route, ejected = best
        trial = list(routes)
        trial[k] = route
        missing = [v for v in blocked if v != p]
        missing.extend(ejected)

        # Immediate reinsertion permits a short chain to complete in one step.
        rng.shuffle(missing)
        trial, missing = self.repair(
            trial, missing, mode=2, noise=0.12, balance=0.04
        )
        return trial, missing

    def rescue(self, routes, blocked):
        a, rng = self.a, self.rng
        best_routes = list(routes)
        best_missing = list(blocked)
        best_cost = self.total(routes)
        current = list(routes)
        missing = list(blocked)
        iteration = 0
        stalled = 0

        while a.best_solution is None:
            a.check()
            iteration += 1
            if not missing:
                if _save(a, current):
                    return current
                current, missing = list(best_routes), list(best_missing)
                if not missing:
                    break
            for p in missing:
                self.penalty[p] += 1

            trial = None
            if iteration % 4 != 0:
                trial = self.ejection(current, missing, depth=2)
            if trial is None or iteration % 4 == 0:
                focus = max(
                    missing,
                    key=lambda p: (self.penalty[p] + rng.random() * 2, -p)
                )
                assigned = self.assignment(current)
                available = list(assigned)
                if not available:
                    count = 0
                else:
                    count = min(
                        len(available),
                        rng.randint(2, min(18, 5 + stalled // 12))
                    )
                if iteration % 12 == 0:
                    remove = rng.sample(available, count)
                else:
                    mode = rng.randrange(3)
                    ranking = [
                        (self.related(focus, p, mode)
                         + rng.random() * self.scale * 2.0, p)
                        for p in available
                    ]
                    remove = [p for _, p in heapq.nsmallest(count, ranking)]
                partial = self.remove_set(current, remove)
                pending = list(missing) + remove
                rng.shuffle(pending)
                trial = self.repair(
                    partial, pending,
                    mode=rng.choice((0, 0, 1, 2)),
                    noise=rng.uniform(0.08, 0.55),
                    balance=rng.uniform(0.0, 0.35),
                    force=focus,
                )

            proposed, unassigned = trial
            if not unassigned:
                if _save(a, proposed):
                    return proposed
            score = self.total(proposed)
            count = len(unassigned)
            if count < len(best_missing) or (
                count == len(best_missing) and score < best_cost - 1.0e-8
            ):
                best_routes = list(proposed)
                best_missing = list(unassigned)
                best_cost = score
                stalled = 0
            else:
                stalled += 1

            if count <= len(missing) or (
                count <= len(best_missing) + 2 and rng.random() < 0.25
            ):
                current, missing = proposed, unassigned
            if stalled and stalled % 25 == 0:
                current, missing = list(best_routes), list(best_missing)
            if stalled and stalled % 70 == 0:
                mode = rng.choice((0, 0, 2, 3, 4))
                rebuilt, leftover = self.repair(
                    [self.empty] * self.m, self.P,
                    mode=mode, noise=rng.uniform(0.08, 0.48),
                    balance=rng.uniform(0.0, 0.48), construction=True,
                )
                if not leftover:
                    if _save(a, rebuilt):
                        return rebuilt
                if len(leftover) <= len(best_missing) + 2:
                    current, missing = rebuilt, leftover
                if len(leftover) < len(best_missing):
                    best_routes, best_missing = list(rebuilt), list(leftover)
                    best_cost = self.total(rebuilt)
                    stalled = 0
        if a.best_routes is not None:
            return list(a.best_routes)
        return best_routes

    def marginal(self, route, p):
        return self.cost(route) - self.cost(self.removed(route, p))

    def destroy(self, routes, count, op):
        a, rng = self.a, self.rng
        count = min(count, self.n)
        if count <= 0:
            return []
        if op == 0:
            return rng.sample(self.P, count)

        chosen = []
        used = set()
        if op in (1, 2, 3):
            seed = rng.choice(self.P)
            chosen.append(seed)
            used.add(seed)
            mode = op - 1
            if count == 1:
                return chosen
            if self.n > 180 and mode == 0 and count <= 30:
                candidates = list(self.near(seed))
            else:
                candidates = [p for p in self.P if p != seed]
            ranking = []
            for i, p in enumerate(candidates):
                if i % 512 == 0:
                    a.check()
                rank = self.related(seed, p, mode)
                rank *= 0.72 + 0.56 * rng.random()
                ranking.append((rank, p))
            for _, p in heapq.nsmallest(count - 1, ranking):
                chosen.append(p)
                used.add(p)
        elif op == 4:
            ranking = []
            for k, route in enumerate(routes):
                if k % 16 == 0:
                    a.check()
                for p in route[1:-1]:
                    if a.pick[p]:
                        benefit = self.marginal(route, p)
                        ranking.append((
                            -(benefit + 0.05 * self.scale)
                            * (0.65 + 0.7 * rng.random()), p
                        ))
            chosen = [p for _, p in heapq.nsmallest(count, ranking)]
            used.update(chosen)
        elif op == 5:
            nonempty = [r for r in routes if len(r) > 2]
            if nonempty:
                route = rng.choice(nonempty)
                anchor = rng.randrange(1, len(route) - 1)
                order = sorted(
                    range(1, len(route) - 1),
                    key=lambda i: abs(i - anchor) + rng.random() * 2.0,
                )
                for i in order:
                    p = a.owner[route[i]]
                    if p not in used:
                        chosen.append(p)
                        used.add(p)
                    if len(chosen) == count:
                        break
        else:
            nonempty = [r for r in routes if len(r) > 2]
            if nonempty:
                route = min(
                    rng.sample(nonempty, min(3, len(nonempty))),
                    key=lambda r: len(r)
                )
                passengers = [p for p in route if a.pick[p]]
                rng.shuffle(passengers)
                chosen = passengers[:count]
                used.update(chosen)

        if len(chosen) < count:
            left = [p for p in self.P if p not in used]
            chosen.extend(rng.sample(left, min(count - len(chosen), len(left))))
        return chosen

    def relocation(self, routes, exhaustive=False):
        """Best improving paired relocation, including within-route reordering."""
        a, rng = self.a, self.rng
        result = list(routes)
        assigned = self.assignment(result)
        order = list(self.P)
        rng.shuffle(order)
        if not exhaustive:
            order = order[:min(14, self.n)]
        elif self.n > 150:
            order = order[:70]
        for ix, p in enumerate(order):
            if ix % 4 == 0:
                a.check()
            k = assigned[p]
            old = result[k]
            reduced = self.removed(old, p)
            saving = self.cost(old) - self.cost(reduced)
            best_gain = 1.0e-8
            best = None
            result[k] = reduced
            target_order = self.route_order(result, p, self.m > 20)
            if k not in target_order:
                target_order.append(k)
            checked_empty = False
            for j in target_order:
                route = result[j]
                if route == self.empty:
                    if checked_empty:
                        continue
                    checked_empty = True
                mv = self.move(route, p)
                if mv is None:
                    continue
                gain = saving - mv[0]
                if gain > best_gain:
                    best_gain = gain
                    best = (j, self.insert(route, p, mv))
            if best is None:
                result[k] = old
            else:
                j, new = best
                result[j] = new
                assigned[p] = j
        return result

    def exchange(self, routes, attempts=18):
        """Paired exchanges on two distinct routes, with exact reinsertion."""
        a, rng = self.a, self.rng
        result = list(routes)
        assigned = self.assignment(result)
        if self.m <= 1 or self.n < 2:
            return result
        for attempt in range(attempts):
            if attempt % 4 == 0:
                a.check()
            p = rng.choice(self.P)
            if rng.random() < 0.75:
                near = self.near(p)
                if not near:
                    continue
                q = rng.choice(near[:min(14, len(near))])
            else:
                q = rng.choice(self.P)
            k, j = assigned[p], assigned[q]
            if k == j:
                continue
            first, second = result[k], result[j]
            r1, r2 = self.removed(first, p), self.removed(second, q)
            m1 = self.move(r1, q)
            if m1 is None:
                continue
            m2 = self.move(r2, p)
            if m2 is None:
                continue
            newcost = self.cost(r1) + m1[0] + self.cost(r2) + m2[0]
            if newcost < self.cost(first) + self.cost(second) - 1.0e-8:
                result[k] = self.insert(r1, q, m1)
                result[j] = self.insert(r2, p, m2)
                assigned[p], assigned[q] = j, k
        return result

    def joint_reinsert(self, routes):
        """Explore several feasible positions for the first of two requests."""
        a, rng = self.a, self.rng
        if self.n < 2:
            return list(routes)
        p = rng.choice(self.P)
        near = self.near(p)
        if not near:
            return list(routes)
        q = rng.choice(near[:min(10, len(near))])
        reduced = self.remove_set(routes, [p, q])
        baseline = self.total(routes)
        reduced_cost = self.total(reduced)
        best_cost = baseline
        best = list(routes)
        for first, second in ((p, q), (q, p)):
            a.check()
            options = self.choices(reduced, first, self.m > 14)
            for _, k, mv in options[:4]:
                r = reduced[k]
                variants = [mv]
                if len(r) > 2:
                    for index, alternate in enumerate(self._positions(r, first)):
                        if index % 32 == 0:
                            a.check()
                        if alternate[1:] == mv[1:]:
                            continue
                        if alternate[0] > mv[0] + 1.3 * self.scale:
                            break
                        if len(variants) >= 4:
                            break
                        rr = self.insert(r, first, alternate)
                        if _schedule(a, rr) is not None:
                            variants.append(alternate)

                for alternative in variants:
                    if reduced_cost + alternative[0] >= best_cost - 1.0e-9:
                        continue
                    trial = list(reduced)
                    trial[k] = self.insert(r, first, alternative)
                    choices = self.choices(trial, second, self.m > 14)
                    if not choices:
                        continue
                    _, j, second_mv = choices[0]
                    value = reduced_cost + alternative[0] + second_mv[0]
                    if value < best_cost - 1.0e-8:
                        trial[j] = self.insert(trial[j], second, second_mv)
                        best, best_cost = trial, value
        return best

    def select_operator(self):
        u = self.rng.random() * sum(self.operator_weights)
        for i, weight in enumerate(self.operator_weights):
            u -= weight
            if u <= 0.0:
                return i
        return len(self.operator_weights) - 1

    def adapt(self):
        for i, weight in enumerate(self.operator_weights):
            if self.operator_uses[i]:
                average = self.operator_scores[i] / self.operator_uses[i]
                self.operator_weights[i] = min(
                    8.0, max(0.25, 0.78 * weight + 0.22 * (0.5 + average))
                )
            self.operator_scores[i] = 0.0
            self.operator_uses[i] = 0

    def improve(self):
        a, rng = self.a, self.rng
        if a.best_routes is None or self.n <= 1:
            return
        current = list(a.best_routes)
        current_cost = a.best_cost
        a.check()

        initial = self.relocation(current, exhaustive=True)
        initial = self.exchange(initial, attempts=min(45, self.n * 2))
        initial_cost = self.total(initial)
        if initial_cost < current_cost - 1.0e-8:
            if _save(a, initial):
                current = initial
                current_cost = initial_cost

        iteration = 0
        stagnant = 0
        phase = 0
        temperature_base = max(0.2, 0.43 * self.scale)
        max_destroy = min(
            self.n, 28 if self.n > 100 else max(5, int(0.43 * self.n))
        )

        while True:
            a.check()
            iteration += 1
            stagnant += 1
            phase += 1
            if iteration % 90 == 0:
                self.adapt()
            if stagnant >= 240:
                current = list(a.best_routes)
                current_cost = a.best_cost
                stagnant = 0
                phase = 0
            if phase >= 180:
                phase = 0
            temperature = temperature_base * (0.055 ** (phase / 180.0))
            if stagnant > 100:
                temperature *= 1.65

            op = self.select_operator()
            self.operator_uses[op] += 1
            trial = None
            if iteration % 23 == 0:
                trial = self.joint_reinsert(current)
            elif iteration % 17 == 0:
                trial = self.exchange(current, attempts=25)
            elif iteration % 11 == 0:
                trial = self.relocation(current)
            else:
                upper = min(max_destroy, max(3, 5 + stagnant // 12))
                if rng.random() < 0.18:
                    upper = max_destroy
                lower = min(upper, 2)
                count = rng.randint(lower, max(lower, upper))
                if op == 6:
                    count = min(
                        max_destroy,
                        max(count, int(0.8 * self.n / max(1, self.m)))
                    )
                pending = self.destroy(current, count, op)
                reduced = self.remove_set(current, pending)
                mode = rng.choices((0, 1, 2), weights=(6, 2, 3), k=1)[0]
                noise = rng.choice((0.0, 0.0, 0.07, 0.14, 0.28, 0.45))
                if stagnant > 100:
                    noise = max(noise, 0.15)
                trial, missing = self.repair(
                    reduced, pending, mode=mode, noise=noise,
                    balance=0.0 if rng.random() < 0.86 else 0.06,
                )
                if missing and len(missing) <= 2 and rng.random() < 0.4:
                    fix = self.ejection(trial, missing, depth=1)
                    if fix is not None:
                        trial, missing = fix
                if missing and rng.random() < 0.35:
                    rng.shuffle(pending)
                    trial, missing = self.repair(
                        reduced, pending, mode=2, noise=0.2,
                        force=missing[0],
                    )
                if missing:
                    continue

            if trial is None:
                continue
            value = self.total(trial)
            if value < current_cost - 1.0e-8 and iteration % 3 == 0:
                improved = self.relocation(trial)
                new_value = self.total(improved)
                if new_value < value:
                    trial, value = improved, new_value

            if value < a.best_cost - 1.0e-8:
                if _save(a, trial):
                    self.operator_scores[op] += 12.0
                    current = trial
                    current_cost = a.best_cost
                    stagnant = 0
                    continue

            delta = value - current_cost
            if delta < -1.0e-8:
                self.operator_scores[op] += 4.0
                current, current_cost = trial, value
            elif abs(delta) <= 1.0e-8:
                if trial != current:
                    self.operator_scores[op] += 0.7
                    current, current_cost = trial, value
            elif (
                delta <= 4.5 * self.scale
                and value <= a.best_cost + max(
                    3.5 * self.scale, 0.055 * a.best_cost
                )
                and rng.random() < math.exp(-delta / max(1.0e-8, temperature))
            ):
                self.operator_scores[op] += 1.0
                current, current_cost = trial, value


def _run_search(a):
    search = _Search(a)
    try:
        routes, missing = search.initialize()
        if missing and a.best_solution is None:
            search.rescue(routes, missing)
        elif not missing and a.best_solution is None:
            _save(a, routes)
    except _StopSearch:
        return
    except Exception:
        # A clean sequential insertion pass is independent of the regret
        # ranking and provides a recovery path after a construction error.
        try:
            routes = [a.empty] * a.m
            ordered = sorted(search.P, key=lambda p: (search.center[p], p))
            routes, missing = search.repair(
                routes, ordered, mode=2, balance=0.1
            )
            if not missing:
                _save(a, routes)
            elif a.best_solution is None:
                search.rescue(routes, missing)
        except Exception:
            pass

    if a.best_solution is not None:
        try:
            search.improve()
        except Exception:
            pass
# EVOLVE-BLOCK-END


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)
    fallback = {
        "objective_value": 0.0,
        "routes": {},
        "service_times": {},
        "ride_times": {},
    }
    a = None
    try:
        # Reserve a small part of the internal budget for final validation.
        reserve = min(0.65, max(0.08, (deadline - start) * 0.012))
        a = _Problem(instance, deadline - reserve)
        _run_search(a)
    except Exception:
        pass

    if a is not None and a.best_solution is not None:
        verified = a.best_solution
        try:
            a.deadline = deadline
            if time.monotonic() < deadline and _validate(a, verified):
                return verified
        except Exception:
            pass
        # Incumbents are independently checked before being saved and are
        # never mutated by the route search.
        return verified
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
