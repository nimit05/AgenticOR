def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
import math
import random
import numpy as np


def _edge_cost(travel, a, b):
    if a > b:
        a, b = b, a
    try:
        return int(travel[f"({a},{b})"])
    except KeyError:
        return int(travel[f"({a}, {b})"])


def _validate(instance, route):
    """Validate an internal zero-based cyclic ordering against the original data."""
    try:
        n = int(instance["n"])
        depot = int(instance["depot"])
        budget = int(instance["t0"])
        travel = instance["travel_times"]
        prizes = instance["prizes"]

        nodes = [int(v) + 1 for v in route]
        m = len(nodes)
        if m < 3 or m > n or nodes[0] != depot:
            return None
        if len(set(nodes)) != m or any(v < 1 or v > n for v in nodes):
            return None

        tour = nodes + [depot]
        edges = []
        used = set()
        degree = {}
        total = 0
        for a, b in zip(tour, tour[1:]):
            if a == b:
                return None
            u, v = (a, b) if a < b else (b, a)
            if (u, v) in used:
                return None
            used.add((u, v))
            edges.append([u, v])
            total += _edge_cost(travel, u, v)
            if total > budget:
                return None
            degree[a] = degree.get(a, 0) + 1
            degree[b] = degree.get(b, 0) + 1

        if len(edges) != m or len(used) != m:
            return None
        if set(degree) != set(nodes) or any(d != 2 for d in degree.values()):
            return None

        # The consecutive edges of this simple closed ordering certify connectivity.
        value = sum(int(prizes[str(v)]) for v in nodes)
        objective = float(value)
        if not math.isfinite(objective):
            return None

        return {
            "objective_value": objective,
            "visited_nodes": nodes,
            "edges": edges,
            "tour": tour,
        }
    except Exception:
        return None


class _Incumbent:
    def __init__(self, instance, root, budget):
        self.instance = instance
        self.root = root
        self.budget = budget
        self.route = ()
        self.value = -1
        self.length = 0
        self.answer = None

    def save(self, route, value=None, length=None):
        if len(route) < 3:
            return False
        if value is not None:
            if value < self.value:
                return False
            if value == self.value and length is not None and length >= self.length:
                return False
        try:
            a = tuple(map(int, route))
            if a[0] != self.root:
                k = a.index(self.root)
                a = a[k:] + a[:k]
            answer = _validate(self.instance, a)
            if answer is None:
                return False
            prizes = self.instance["prizes"]
            travel = self.instance["travel_times"]
            actual_value = sum(int(prizes[str(v)]) for v in answer["visited_nodes"])
            actual_length = sum(_edge_cost(travel, u, v) for u, v in answer["edges"])
            if (actual_value, -actual_length) <= (self.value, -self.length):
                return False
            self.route = a
            self.value = actual_value
            self.length = actual_length
            self.answer = answer
            return True
        except Exception:
            return False


def _early_seed(instance, root, budget, best, stop):
    """Obtain a witness before allocating and filling the dense matrix."""
    n = int(instance["n"])
    travel = instance["travel_times"]
    prizes = instance["prizes"]
    near = []
    for v in range(n):
        if v == root:
            continue
        if v % 128 == 0 and time.monotonic() >= stop:
            return
        d = _edge_cost(travel, root + 1, v + 1)
        if d <= budget:
            near.append((d, -int(prizes[str(v + 1)]), v))
    near.sort()
    limit = min(48, len(near))
    candidate = None
    for i in range(limit):
        if time.monotonic() >= stop:
            break
        di, pi, u = near[i]
        for j in range(i + 1, min(len(near), 128)):
            dj, pj, v = near[j]
            if di + dj > budget:
                break
            length = di + dj + _edge_cost(travel, u + 1, v + 1)
            if length <= budget:
                item = (-pi - pj, -length, u, v)
                if candidate is None or item > candidate:
                    candidate = item
        if candidate is not None:
            best.save([root, candidate[2], candidate[3]])
            if i >= 3:
                return


def _read_costs(instance, stop):
    n = int(instance["n"])
    travel = instance["travel_times"]
    if time.monotonic() >= stop:
        return None
    maximum = int(max(travel.values(), default=0))
    if maximum <= 127:
        dtype = np.int8
    elif maximum <= 32767:
        dtype = np.int16
    elif maximum <= 2147483647:
        dtype = np.int32
    elif maximum <= 2**63 - 1:
        dtype = np.int64
    else:
        dtype = object

    if time.monotonic() >= stop:
        return None
    c = np.zeros((n, n), dtype=dtype)
    # Filling contiguous upper rows avoids creating a second representation
    # of the complete edge dictionary.
    spaces = "(1,2)" not in travel and "(1, 2)" in travel
    suffix = [str(j + 1) + ")" for j in range(n)]
    for i in range(n - 1):
        if i % 8 == 0 and time.monotonic() >= stop:
            return None
        prefix = "(" + str(i + 1) + (", " if spaces else ",")
        row = [travel[prefix + suffix[j]] for j in range(i + 1, n)]
        c[i, i + 1:] = row
        c[i + 1:, i] = c[i, i + 1:]
    return c


def _route_length(c, route):
    if not route:
        return 0
    a = np.asarray(route, dtype=np.intp)
    if c.dtype == object:
        return sum(int(c[route[k - 1], route[k]]) for k in range(len(route)))
    return int(c[a, np.roll(a, -1)].sum(dtype=np.int64))


def _minimum_depot_cycle(c, r, budget, stop, best):
    """Dense Dijkstra followed by a scan of fundamental cycles through r."""
    n = len(c)
    dist = [int(c[r, i]) for i in range(n)]
    parent = [r] * n
    branch = list(range(n))
    fixed = [False] * n
    fixed[r] = True
    branch[r] = -1
    dist[r] = 0

    # Use vectorized distances when all intermediate sums fit signed int64.
    maximum = int(c.max())
    safe = maximum <= (2**62 - 1) // max(2, n)
    if safe:
        inf = np.iinfo(np.int64).max
        d = np.asarray(dist, dtype=np.int64)
        done = np.zeros(n, dtype=bool)
        done[r] = True
        par = np.full(n, r, dtype=np.intp)
        branches = np.arange(n, dtype=np.intp)
        branches[r] = -1
        for _ in range(n - 1):
            if time.monotonic() >= stop:
                return
            u = int(np.argmin(np.where(done, inf, d)))
            if int(d[u]) > budget:
                break
            done[u] = True
            alt = d[u] + c[u].astype(np.int64, copy=False)
            improve = (~done) & (alt < d)
            d[improve] = alt[improve]
            par[improve] = u
            branches[improve] = branches[u]
        dist = d.tolist()
        parent = par.tolist()
        branch = branches.tolist()
        fixed = done.tolist()
    else:
        for _ in range(n - 1):
            if time.monotonic() >= stop:
                return
            u = min((i for i in range(n) if not fixed[i]),
                    key=dist.__getitem__, default=-1)
            if u < 0 or dist[u] > budget:
                break
            fixed[u] = True
            for v in range(n):
                if not fixed[v]:
                    alt = dist[u] + int(c[u, v])
                    if alt < dist[v]:
                        dist[v] = alt
                        parent[v] = u
                        branch[v] = branch[u]

    def path(v):
        result = []
        while v != r:
            result.append(v)
            v = parent[v]
        result.append(r)
        result.reverse()
        return result

    shortest = budget + 1
    for v in range(n):
        if v == r or not fixed[v] or parent[v] == r:
            continue
        val = dist[v] + int(c[r, v])
        if val < shortest:
            shortest = val
            best.save(path(v))

    if safe:
        d = np.asarray(dist, dtype=np.int64)
        branches = np.asarray(branch, dtype=np.intp)
        done = np.asarray(fixed, dtype=bool)
        done[r] = False
        for u in range(n):
            if time.monotonic() >= stop:
                return
            if not done[u] or dist[u] >= shortest:
                continue
            valid = done & (branches != branches[u])
            valid[:u + 1] = False
            if not valid.any():
                continue
            vals = d + c[u].astype(np.int64, copy=False) + dist[u]
            vals[~valid] = np.iinfo(np.int64).max
            v = int(vals.argmin())
            val = int(vals[v])
            if val < shortest:
                shortest = val
                best.save(path(u) + path(v)[:0:-1])
    else:
        for u in range(n):
            if time.monotonic() >= stop:
                return
            if u == r or not fixed[u]:
                continue
            for v in range(u + 1, n):
                if v == r or not fixed[v] or branch[u] == branch[v]:
                    continue
                val = dist[u] + int(c[u, v]) + dist[v]
                if val < shortest:
                    shortest = val
                    best.save(path(u) + path(v)[:0:-1])


# EVOLVE-BLOCK-START
def _triangle_seeds(c, p, r, budget, stop, best):
    n = len(c)
    d = c[r].astype(np.int64)
    ids = np.arange(n)
    records = []
    shortest = None
    richest = None
    efficient = None
    for i in range(n):
        if time.monotonic() >= stop:
            break
        if i == r or int(d[i]) > budget:
            continue
        lengths = d + c[i].astype(np.int64, copy=False) + d[i]
        valid = (ids > i) & (ids != r) & (lengths <= budget)
        js = np.flatnonzero(valid)
        if not js.size:
            continue
        ls = lengths[js]
        ps = p[js] + p[i]
        j1 = int(js[np.argmin(ls)])
        j2 = int(js[np.argmax(ps)])
        j3 = int(js[np.argmax(ps / np.maximum(ls, 0.25))])
        for j in (j1, j2, j3):
            length = int(lengths[j])
            prize = int(p[i]) + int(p[j]) + int(p[r])
            route = (r, i, j)
            s = (length, -prize, route)
            q = (-prize, length, route)
            e = (-prize / max(0.25, length), length, route)
            if shortest is None or s < shortest:
                shortest = s
            if richest is None or q < richest:
                richest = q
                best.save(route, prize, length)
            if efficient is None or e < efficient:
                efficient = e
        if len(records) < 64 or i % max(1, n // 48) == 0:
            records.append((r, i, j3))

    seeds = []
    for record in (shortest, efficient, richest):
        if record is not None and record[2] not in seeds:
            seeds.append(record[2])
    for a in records:
        if a not in seeds:
            seeds.append(a)
    return seeds


def _neighbors(c, p, stop):
    n = len(c)
    width = min(n - 1, 12 if n <= 1500 else 24)
    result = np.empty((n, width), dtype=np.intp)
    if width <= 0:
        return result
    scale = max(1, int(p.max()))
    prize_bias = p.astype(np.float64) * (0.35 / scale)
    block = max(1, min(128, 500000 // max(1, n)))
    for lo in range(0, n, block):
        if time.monotonic() >= stop:
            return None
        hi = min(n, lo + block)
        a = c[lo:hi].astype(np.float64) - prize_bias
        a[np.arange(hi - lo), np.arange(lo, hi)] = np.inf
        part = np.argpartition(a, width - 1, axis=1)[:, :width]
        costs = np.take_along_axis(a, part, axis=1)
        order = np.argsort(costs, axis=1, kind="stable")
        result[lo:hi] = np.take_along_axis(part, order, axis=1)
    return result


class _Search:
    def __init__(self, c, p, root, budget, best, stop):
        self.c = c
        self.p = p
        self.n = len(c)
        self.r = root
        self.budget = budget
        self.best = best
        self.stop = stop
        self.rng = random.Random(19980317)
        self.ng = np.random.default_rng(19980317)
        self.ids = np.arange(self.n, dtype=np.intp)
        self.pf = p.astype(np.float64)
        self.total = sum(map(int, p))
        self.near = None
        self.elite = []
        self.scale = max(1.0, float(p.max()))
        self.wide = np.int32 if int(c.max()) < 200000000 else np.int64
        self.inf = np.iinfo(self.wide).max // 2
        self.calls = 0

    def expired(self):
        return time.monotonic() >= self.stop

    def evaluate(self, route):
        a = np.asarray(route, dtype=np.intp)
        return int(self.p[a].sum(dtype=np.int64)), _route_length(self.c, route)

    def retain(self, route, value, length):
        if len(route) < 3 or length > self.budget:
            return False
        if value > self.best.value or (
                value == self.best.value and length < self.best.length):
            return self.best.save(route, value, length)
        return False

    def archive(self, route, value, length):
        if len(route) < 3 or length > self.budget:
            return
        key = (value, -length)
        if len(self.elite) >= 12 and key < self.elite[-1][:2]:
            return
        signature = frozenset(route)
        for k, item in enumerate(self.elite):
            if item[3] == signature:
                if key > item[:2]:
                    self.elite[k] = (value, -length, tuple(route), signature)
                    self.elite.sort(key=lambda x: x[:2], reverse=True)
                return
        self.elite.append((value, -length, tuple(route), signature))
        self.elite.sort(key=lambda x: x[:2], reverse=True)
        del self.elite[12:]

    def _scan_insertions(self, vertices, route, delta, support, until):
        """Refresh exact best insertion edges for a specified subset of cities."""
        if not len(vertices):
            return True
        x = np.asarray(route, dtype=np.intp)
        y = np.roll(x, -1)
        edges = self.c[x, y].astype(self.wide)
        block = max(1, min(512, 250000 // len(x)))
        for lo in range(0, len(vertices), block):
            if time.monotonic() >= until:
                return False
            u = vertices[lo:lo + block]
            z = self.c[u[:, None], x].astype(self.wide)
            z += self.c[u[:, None], y]
            z -= edges
            pos = z.argmin(axis=1)
            delta[u] = z[np.arange(len(u)), pos]
            support[u] = x[pos]
        return True

    def insert(self, route, value, length, mode=0, noise=0.0,
               until=None, max_add=None, bias=None):
        """Incremental best-edge insertion with exact invalidation."""
        if until is None:
            until = self.stop
        else:
            until = min(until, self.stop)
        if len(route) < 2 or len(route) == self.n:
            return route, value, length

        n = self.n
        c = self.c
        active = np.ones(n, dtype=bool)
        active[route] = False
        delta = np.full(n, self.inf, dtype=self.wide)
        support = np.full(n, -1, dtype=np.intp)
        succ = np.full(n, -1, dtype=np.intp)
        a = np.asarray(route, dtype=np.intp)
        succ[a] = np.roll(a, -1)
        if not self._scan_insertions(np.flatnonzero(active), route,
                                     delta, support, until):
            return route, value, length

        weights = self.pf.copy()
        if noise > 0:
            weights *= self.ng.uniform(1.0 - noise, 1.0 + noise, n)
        if bias is not None:
            weights *= bias
        added = 0
        last_saved = value

        while time.monotonic() < until:
            if max_add is not None and added >= max_add:
                break
            feasible = active & (delta <= self.budget - length)
            feasible &= (self.p > 0) | (delta < 0)
            if not feasible.any():
                break
            free = feasible & (delta <= 0)
            if free.any():
                candidates = np.flatnonzero(free)
                score = weights[candidates] - delta[candidates] * self.scale
            else:
                candidates = np.flatnonzero(feasible)
                ds = delta[candidates].astype(np.float64)
                if mode == 0:
                    score = weights[candidates] / ds
                elif mode == 1:
                    score = weights[candidates] / np.sqrt(ds)
                elif mode == 2:
                    score = weights[candidates] / (ds + 0.75)
                elif mode == 3:
                    score = weights[candidates] / np.power(ds, 1.45)
                elif mode == 4:
                    score = weights[candidates] / (1.0 + 0.15 * ds)
                else:
                    score = weights[candidates] / ds
                    # Estimate regret on the leading insertion alternatives.
                    count = min(12, len(candidates))
                    top = np.argpartition(-score, count - 1)[:count]
                    nodes = candidates[top]
                    x = np.asarray(route, dtype=np.intp)
                    y = succ[x]
                    costs = c[nodes[:, None], x].astype(self.wide)
                    costs += c[nodes[:, None], y]
                    costs -= c[x, y].astype(self.wide)
                    second = np.partition(costs, 1, axis=1)[:, 1]
                    regret = np.minimum(4.0, second - delta[nodes])
                    score[top] *= 1.0 + 0.10 * regret

            if noise > 0.18 and len(candidates) > 1 and self.rng.random() < 0.22:
                count = min(4, len(candidates))
                top = np.argpartition(-score, count - 1)[:count]
                u = int(candidates[int(top[self.rng.randrange(count)])])
            else:
                u = int(candidates[int(score.argmax())])

            left = int(support[u])
            right = int(succ[left])
            if left < 0 or right < 0:
                break
            inc = int(delta[u])
            route.insert(route.index(left) + 1, u)
            succ[left] = u
            succ[u] = right
            active[u] = False
            length += inc
            value += int(self.p[u])
            added += 1

            if value > self.best.value and (
                    added <= 3 or added % 32 == 0 or value == self.total):
                self.retain(route, value, length)
                last_saved = value
            if len(route) == n or value == self.total:
                break
            if max_add is not None and added >= max_add:
                break

            invalid = active & (support == left)
            delta[invalid] = self.inf
            remaining = np.flatnonzero(active & ~invalid)
            if len(remaining):
                du = c[u, remaining].astype(self.wide)
                d1 = du + c[left, remaining] - int(c[left, u])
                d2 = du + c[right, remaining] - int(c[u, right])
                new = np.minimum(d1, d2)
                change = new < delta[remaining]
                improved = remaining[change]
                delta[improved] = new[change]
                support[improved] = np.where(
                    d1[change] <= d2[change], left, u)
            if invalid.any():
                if not self._scan_insertions(np.flatnonzero(invalid), route,
                                             delta, support, until):
                    break

        if value != last_saved or length <= self.best.length:
            self.retain(route, value, length)
        return route, value, length

    def _candidate_edges(self, route):
        """Return edge-position pairs for bounded large-tour neighborhoods."""
        a = np.asarray(route, dtype=np.intp)
        m = len(a)
        pos = np.full(self.n, -1, dtype=np.intp)
        pos[a] = np.arange(m)
        neighbor_pos = pos[self.near[a]]
        i, k = np.nonzero(neighbor_pos >= 0)
        j = neighbor_pos[i, k]
        return a, i, j

    def two_opt(self, route, length, passes):
        c = self.c
        m = len(route)
        if m < 4:
            return route, length
        for _ in range(passes):
            if self.expired():
                break
            if m <= 350 or self.near is None:
                a = np.asarray(route, dtype=np.intp)
                b = np.roll(a, -1)
                edges = c[a, b].astype(self.wide)
                best_delta = 0
                best_pair = None
                block = max(1, min(m, 180000 // m))
                columns = np.arange(m)
                for lo in range(0, m, block):
                    if self.expired():
                        return route, length
                    hi = min(m, lo + block)
                    d = c[a[lo:hi, None], a].astype(self.wide)
                    d += c[b[lo:hi, None], b]
                    d -= edges[lo:hi, None]
                    d -= edges
                    rows = np.arange(lo, hi)[:, None]
                    d[columns <= rows + 1] = 0
                    if lo == 0:
                        d[0, -1] = 0
                    k = int(d.argmin())
                    ii, jj = divmod(k, m)
                    if int(d[ii, jj]) < best_delta:
                        best_delta = int(d[ii, jj])
                        best_pair = (lo + ii, jj)
                if best_pair is None:
                    break
                i, j = best_pair
            else:
                a, i0, j0 = self._candidate_edges(route)
                i = np.minimum(i0, j0)
                j = np.maximum(i0, j0)
                valid = (j - i > 1) & (j - i < m - 1)
                i = i[valid]
                j = j[valid]
                if not len(i):
                    break
                b = np.roll(a, -1)
                d = c[a[i], a[j]].astype(self.wide)
                d += c[b[i], b[j]]
                d -= c[a[i], b[i]]
                d -= c[a[j], b[j]]
                k = int(d.argmin())
                best_delta = int(d[k])
                if best_delta >= 0:
                    break
                i, j = int(i[k]), int(j[k])
            route[i + 1:j + 1] = reversed(route[i + 1:j + 1])
            length += best_delta
        return route, length

    def relocate(self, route, length, size, passes):
        """Or-opt: relocate a consecutive nondepot segment, optionally reversed."""
        c = self.c
        m = len(route)
        if m <= size + 2:
            return route, length
        for _ in range(passes):
            if self.expired():
                break
            a = np.asarray(route, dtype=np.intp)
            b = np.roll(a, -1)
            starts = np.arange(1, m - size + 1)
            best_move = None
            best_delta = 0
            if m <= 280 or self.near is None:
                block = max(1, min(len(starts), 160000 // m))
                for lo in range(0, len(starts), block):
                    if self.expired():
                        return route, length
                    s = starts[lo:lo + block]
                    t = s + size - 1
                    left, right = a[s - 1], b[t]
                    first, last = a[s], a[t]
                    removal = c[left, right].astype(self.wide)
                    removal -= c[left, first]
                    removal -= c[last, right]
                    cols = np.arange(m)
                    valid = (cols < s[:, None] - 1) | (cols > t[:, None])
                    for rev in range(1 if size == 1 else 2):
                        x, y = (last, first) if rev else (first, last)
                        d = c[x[:, None], a].astype(self.wide)
                        d += c[y[:, None], b]
                        d -= c[a, b].astype(self.wide)
                        d += removal[:, None]
                        d[~valid] = 0
                        k = int(d.argmin())
                        ii, jj = divmod(k, m)
                        if int(d[ii, jj]) < best_delta:
                            best_delta = int(d[ii, jj])
                            best_move = (int(s[ii]), jj, rev)
            else:
                pos = np.full(self.n, -1, dtype=np.intp)
                pos[a] = np.arange(m)
                for rev in range(1 if size == 1 else 2):
                    t = starts + size - 1
                    first = a[t] if rev else a[starts]
                    q = pos[self.near[first]]
                    ii, kk = np.nonzero(q >= 0)
                    j = q[ii, kk]
                    s = starts[ii]
                    t = s + size - 1
                    valid = (j < s - 1) | (j > t)
                    j, s, t = j[valid], s[valid], t[valid]
                    if not len(j):
                        continue
                    x, y = (a[t], a[s]) if rev else (a[s], a[t])
                    d = c[a[s - 1], b[t]].astype(self.wide)
                    d -= c[a[s - 1], a[s]]
                    d -= c[a[t], b[t]]
                    d += c[a[j], x]
                    d += c[y, b[j]]
                    d -= c[a[j], b[j]]
                    k = int(d.argmin())
                    if int(d[k]) < best_delta:
                        best_delta = int(d[k])
                        best_move = (int(s[k]), int(j[k]), rev)

            if best_move is None:
                break
            s, j, rev = best_move
            segment = route[s:s + size]
            if rev:
                segment.reverse()
            del route[s:s + size]
            if j >= s + size:
                j -= size
            route[j + 1:j + 1] = segment
            length += best_delta
        return route, length

    def exchange(self, route, value, length, passes, allow_equal=True):
        """Replace one visited nondepot city by a better unvisited one."""
        c, p = self.c, self.p
        m = len(route)
        if m >= self.n or m < 3:
            return route, value, length
        for _ in range(passes):
            if self.expired():
                break
            active = np.ones(self.n, dtype=bool)
            active[route] = False
            u = np.flatnonzero(active)
            if not len(u):
                break
            a = np.asarray(route, dtype=np.intp)
            prev = a[:-1]
            nxt = np.roll(a, -1)[1:]
            old = a[1:]
            base = c[prev, old].astype(self.wide) + c[old, nxt]
            slack = self.budget - length
            best_key = (0, 0)
            move = None
            if len(u) * (m - 1) <= 350000 or self.near is None:
                block = max(1, min(len(u), 180000 // max(1, m - 1)))
                for lo in range(0, len(u), block):
                    if self.expired():
                        return route, value, length
                    v = u[lo:lo + block]
                    d = c[v[:, None], prev].astype(self.wide)
                    d += c[v[:, None], nxt]
                    d -= base
                    gains = p[v, None] - p[old]
                    valid = (d <= slack) & (gains > 0)
                    if allow_equal:
                        valid |= (d <= slack) & (gains == 0) & (d < 0)
                    if not valid.any():
                        continue
                    gain = int(np.max(gains, where=valid, initial=0))
                    mask = valid & (gains == gain)
                    dd = np.where(mask, d, self.inf)
                    k = int(dd.argmin())
                    i, j = divmod(k, m - 1)
                    key = (gain, -int(d[i, j]))
                    if key > best_key:
                        best_key = key
                        move = (j + 1, int(v[i]), int(d[i, j]), gain)
            else:
                for endpoints in (prev, nxt):
                    candidates = self.near[endpoints]
                    ii, kk = np.nonzero(active[candidates])
                    if not len(ii):
                        continue
                    v = candidates[ii, kk]
                    d = c[v, prev[ii]].astype(self.wide)
                    d += c[v, nxt[ii]]
                    d -= base[ii]
                    gains = p[v] - p[old[ii]]
                    valid = (d <= slack) & (gains > 0)
                    if allow_equal:
                        valid |= (d <= slack) & (gains == 0) & (d < 0)
                    if not valid.any():
                        continue
                    gain = int(np.max(gains, where=valid, initial=0))
                    q = np.where(valid & (gains == gain), d, self.inf)
                    k = int(q.argmin())
                    key = (gain, -int(d[k]))
                    if key > best_key:
                        best_key = key
                        move = (int(ii[k]) + 1, int(v[k]), int(d[k]), gain)
            if move is None:
                break
            j, v, d, gain = move
            route[j] = v
            length += d
            value += gain
            self.retain(route, value, length)
        return route, value, length

    def descend(self, route, value, length, rounds=3, heavy=False):
        for _ in range(rounds):
            if self.expired() or value == self.total:
                break
            initial = (value, length)
            route, length = self.two_opt(route, length, 18 if heavy else 5)
            route, length = self.relocate(route, length, 1, 6 if heavy else 2)
            if heavy or self.rng.random() < 0.45:
                route, length = self.relocate(route, length, 2, 3 if heavy else 1)
            if heavy and len(route) >= 7:
                route, length = self.relocate(route, length, 3, 2)
            self.retain(route, value, length)
            if self.expired():
                break
            route, value, length = self.insert(
                route, value, length, mode=0, noise=0.0)
            route, value, length = self.exchange(
                route, value, length, 8 if heavy else 3)
            if (value, length) == initial:
                break
        self.retain(route, value, length)
        return route, value, length

    def destroy(self, route, strength, strategy):
        m = len(route)
        count = min(m - 2, max(1, int((m - 1) * strength)))
        if count <= 0:
            return route.copy()
        a = np.asarray(route, dtype=np.intp)
        if strategy == 0:
            rem = self.rng.sample(range(1, m), count)
        elif strategy == 1:
            start = self.rng.randrange(1, m)
            rem = [1 + (start - 1 + k) % (m - 1) for k in range(count)]
        elif strategy == 2:
            center = route[self.rng.randrange(1, m)]
            score = self.c[center, a[1:]].astype(np.float64)
            score += self.ng.random(m - 1) * max(1.0, float(score.mean()) * 0.5)
            rem = (np.argpartition(score, count - 1)[:count] + 1).tolist()
        else:
            x = a[1:]
            prev = a[:-1]
            nxt = np.roll(a, -1)[1:]
            saving = self.c[prev, x].astype(np.float64)
            saving += self.c[x, nxt]
            saving -= self.c[prev, nxt]
            if strategy == 3:
                score = (self.pf[x] + 1.0) / np.maximum(0.35, saving)
            elif strategy == 4:
                score = self.pf[x] + 1.0
            else:
                score = -saving + 0.45 * self.pf[x] / self.scale
            score += self.ng.random(m - 1) * (
                max(1.0, float(np.std(score))) * 0.75)
            rem = (np.argpartition(score, count - 1)[:count] + 1).tolist()
        removed = set(rem)
        return [v for i, v in enumerate(route) if i not in removed]

    def repair_budget(self, route, value, length):
        """Restore a potentially over-budget route without assuming metricity."""
        while length > self.budget and len(route) > 3 and not self.expired():
            a = np.asarray(route, dtype=np.intp)
            x = a[1:]
            prev = a[:-1]
            nxt = np.roll(a, -1)[1:]
            saving = self.c[prev, x].astype(self.wide)
            saving += self.c[x, nxt]
            saving -= self.c[prev, nxt]
            good = saving > 0
            if not good.any():
                break
            usefulness = np.minimum(saving, length - self.budget)
            ratio = np.where(good, usefulness / (self.pf[x] + 1.0), -1.0)
            k = int(ratio.argmax())
            length -= int(saving[k])
            value -= int(self.p[route[k + 1]])
            del route[k + 1]
        return route, value, length

    def path_search(self, route, value, length, depth, width):
        """Beam search on an opened cycle.

        Endpoint rotations reconnect distant parts of the tour without changing
        the visited set. Extensions and endpoint deletions make larger exchanges
        possible even when no direct feasible one-city replacement exists.
        """
        if self.near is None or len(route) < 4 or self.expired():
            return route, value, length
        c, p, rng = self.c, self.p, self.rng
        m = len(route)
        # Cut either a costly edge or a random edge. Sometimes remove a
        # short consecutive string before exploring the open route.
        if rng.random() < 0.55:
            a = np.asarray(route, dtype=np.intp)
            costs = c[a, np.roll(a, -1)].astype(np.float64)
            costs += self.ng.random(m) * 0.85
            k = int(costs.argmax())
        else:
            k = rng.randrange(m)
        path = route[k + 1:] + route[:k + 1]
        opened = length - int(c[path[-1], path[0]])
        reward = value
        if rng.random() < 0.65:
            count = min(m - 3, rng.randint(1, min(6, max(1, m // 10))))
            for _ in range(count):
                if path[-1] == self.r:
                    break
                v = path.pop()
                opened -= int(c[path[-1], v])
                reward -= int(p[v])

        price = max(0.1, value / max(1, length)) * rng.uniform(0.55, 1.25)
        beam = [(path, opened, reward)]
        seen = set()
        best_path = route
        best_value = value
        best_length = length
        cap = max(2, int(0.05 * self.budget))
        for level in range(depth):
            if self.expired() or not beam:
                break
            moves = []
            serial = 0
            for h, (path, cost, prize) in enumerate(beam):
                if self.expired():
                    break
                size = len(path)
                if rng.random() < 0.35:
                    path = path[::-1]
                    beam[h] = (path, cost, prize)
                start, end = path[0], path[-1]
                pos = {v: i for i, v in enumerate(path)}
                near = self.near[end]
                # Evaluate closure before extending the path.
                closed = cost + int(c[end, start])
                if size >= 3 and closed <= self.budget and (
                        prize > best_value or
                        (prize == best_value and closed < best_length)):
                    best_path = path.copy()
                    best_value = prize
                    best_length = closed
                    self.retain(best_path, best_value, best_length)
                for vv in near:
                    v = int(vv)
                    j = pos.get(v, -1)
                    if j < 0:
                        new_cost = cost + int(c[end, v])
                        if new_cost > self.budget + cap:
                            continue
                        new_prize = prize + int(p[v])
                        new_end = v
                        new_size = size + 1
                        kind = 0
                        arg = v
                    elif j < size - 2:
                        new_end = path[j + 1]
                        new_cost = cost + int(c[end, v]) - int(c[v, new_end])
                        new_prize = prize
                        new_size = size
                        kind = 1
                        arg = j
                    else:
                        continue
                    sig = (start, new_end, new_cost, new_prize, new_size)
                    if sig in seen:
                        continue
                    closing = int(c[new_end, start])
                    projected = new_cost + closing
                    excess = max(0, new_cost - self.budget)
                    score = (new_prize - price * new_cost
                             - 1.6 * price * excess
                             - 0.20 * price * closing
                             + rng.random() * 0.28 * self.scale)
                    if projected <= self.budget and new_prize > best_value:
                        score += 1.2 * self.scale
                    serial += 1
                    moves.append((score, serial, h, kind, arg, new_cost,
                                  new_prize, sig))

                if size > 3 and end != self.r:
                    new_end = path[-2]
                    new_cost = cost - int(c[end, new_end])
                    new_prize = prize - int(p[end])
                    sig = (start, new_end, new_cost, new_prize, size - 1)
                    if sig not in seen:
                        score = (new_prize - price * new_cost
                                 - 0.20 * price * int(c[new_end, start])
                                 + rng.random() * 0.35 * self.scale)
                        serial += 1
                        moves.append((score, serial, h, 2, 0, new_cost,
                                      new_prize, sig))
            if not moves:
                break
            moves.sort(reverse=True)
            next_beam = []
            parent_count = {}
            for _, _, h, kind, arg, nc, npz, sig in moves:
                if sig in seen:
                    continue
                if parent_count.get(h, 0) >= max(3, width // 2):
                    continue
                seen.add(sig)
                parent_count[h] = parent_count.get(h, 0) + 1
                path = beam[h][0]
                if kind == 0:
                    child = path + [arg]
                elif kind == 1:
                    child = path[:arg + 1] + path[:arg:-1]
                else:
                    child = path[:-1]
                close = nc + int(c[child[-1], child[0]])
                if close <= self.budget and (
                        npz > best_value or
                        (npz == best_value and close < best_length)):
                    best_path = child.copy()
                    best_value = npz
                    best_length = close
                    self.retain(best_path, best_value, best_length)
                next_beam.append((child, nc, npz))
                if len(next_beam) >= width:
                    break
            beam = next_beam
        k = best_path.index(self.r)
        best_path = best_path[k:] + best_path[:k]
        return best_path, best_value, best_length

    def patch_cycles(self, cycles, until):
        """Join disjoint cycles using direct splices and rotated open paths."""
        if not cycles or time.monotonic() >= until:
            return

        c = self.c
        r = self.r
        parts = [list(a) for a in cycles]
        parts.sort(key=lambda a: (r in a, len(a)), reverse=True)

        def rotate_root(a):
            k = a.index(r)
            return a[k:] + a[:k]

        def openings(a, limit):
            # Each opening represents a Hamiltonian path on this component.
            # A rotation can expose a different endpoint without increasing
            # the cost of the open path.
            m = len(a)
            result = []
            seen = set()
            order = list(range(m))
            self.rng.shuffle(order)
            for k in order:
                path = a[k + 1:] + a[:k + 1]
                key = (path[0], path[-1])
                if key not in seen:
                    seen.add(key)
                    result.append((path, -int(c[path[0], path[-1]])))
                if len(result) >= limit:
                    break

            cursor = 0
            while cursor < len(result) and len(result) < limit:
                if cursor % 16 == 0 and time.monotonic() >= until:
                    break
                path, delta = result[cursor]
                cursor += 1
                if self.rng.random() < 0.5:
                    path = path[::-1]
                end = path[-1]
                pos = {v: j for j, v in enumerate(path)}
                neighbors = (self.near[end] if self.near is not None
                             else np.flatnonzero(c[end] == 1))
                for vv in neighbors:
                    v = int(vv)
                    j = pos.get(v, -1)
                    if j < 0 or j >= m - 2:
                        continue
                    nxt = path[j + 1]
                    change = int(c[end, v]) - int(c[v, nxt])
                    if change > 0:
                        continue
                    key = (path[0], nxt)
                    if key in seen:
                        continue
                    seen.add(key)
                    child = path[:j + 1] + path[:j:-1]
                    result.append((child, delta + change))
                    if len(result) >= limit:
                        break
            return result

        while len(parts) > 1 and time.monotonic() < until:
            main = parts[0]
            a = np.asarray(main, dtype=np.intp)
            b = np.roll(a, -1)
            old_a = c[a, b].astype(self.wide)
            best_move = None
            best_delta = self.inf

            # First test all pairs of original cycle edges in both directions.
            for idx in range(1, len(parts)):
                if time.monotonic() >= until:
                    return
                other = parts[idx]
                x = np.asarray(other, dtype=np.intp)
                y = np.roll(x, -1)
                old_b = c[x, y].astype(self.wide)
                for rev in (False, True):
                    u, v = (y, x) if rev else (x, y)
                    d = c[a[:, None], u].astype(self.wide)
                    d += c[b[:, None], v]
                    d -= old_a[:, None]
                    d -= old_b
                    k = int(d.argmin())
                    i, j = divmod(k, len(x))
                    delta = int(d[i, j])
                    if delta < best_delta:
                        path = other[j + 1:] + other[:j + 1]
                        if not rev:
                            path.reverse()
                        merged = main[:i + 1] + path + main[i + 1:]
                        best_move = (idx, merged)
                        best_delta = delta
                if best_delta <= 0:
                    break

            # If a direct splice costs extra, search alternate Hamiltonian
            # paths of each component before sacrificing any collected prize.
            if best_delta > 0 and time.monotonic() < until:
                left = openings(main, min(650, max(48, 3 * len(main))))
                if not left:
                    return
                ls = np.asarray([q[0][0] for q in left], dtype=np.intp)
                le = np.asarray([q[0][-1] for q in left], dtype=np.intp)
                ld = np.asarray([q[1] for q in left], dtype=self.wide)

                for idx in range(1, len(parts)):
                    if time.monotonic() >= until:
                        break
                    other = parts[idx]
                    right = openings(other, min(240, max(24, 5 * len(other))))
                    if not right:
                        continue
                    rs = np.asarray([q[0][0] for q in right], dtype=np.intp)
                    re = np.asarray([q[0][-1] for q in right], dtype=np.intp)
                    rd = np.asarray([q[1] for q in right], dtype=self.wide)
                    for rev in (False, True):
                        u, v = (re, rs) if rev else (rs, re)
                        d = c[le[:, None], u].astype(self.wide)
                        d += c[ls[:, None], v]
                        d += ld[:, None]
                        d += rd
                        k = int(d.argmin())
                        i, j = divmod(k, len(right))
                        delta = int(d[i, j])
                        if delta < best_delta:
                            tail = right[j][0]
                            if rev:
                                tail = tail[::-1]
                            best_move = (idx, left[i][0] + tail)
                            best_delta = delta
                    if best_delta <= 0:
                        break

            if best_move is None:
                return
            idx, merged = best_move
            parts[0] = rotate_root(merged)
            del parts[idx]

            # A partial merge is itself a legitimate connected tour.
            value, length = self.evaluate(parts[0])
            if length <= self.budget:
                self.retain(parts[0], value, length)

        if len(parts) != 1 or time.monotonic() >= until:
            return
        route = rotate_root(parts[0])
        value, length = self.evaluate(route)

        if length > self.budget:
            route, length = self.two_opt(route, length, 8)
            if length > self.budget:
                route, value, length = self.repair_budget(
                    route, value, length)

        if length <= self.budget and len(route) >= 3:
            self.retain(route, value, length)
            self.archive(route, value, length)
            if length < self.budget and time.monotonic() < until:
                route, value, length = self.insert(
                    route, value, length, until=until)
                self.archive(route, value, length)

    def unit_cycle_warmstart(self, until):
        """Generate high-prize connected tours on the minimum-cost edge graph.

        This is a restricted construction heuristic, not a restriction on
        subsequent local search or on the original feasible solution space.
        """
        if self.n < 80 or self.n > 1600:
            return
        if time.monotonic() >= until - 0.5:
            return

        n = self.n
        c = self.c
        r = self.r

        # Positive unit edges give a particularly useful sparse construction
        # graph for the random integer-distance instances.
        if np.count_nonzero(c == 0) != n:
            return
        target = min(n, int(self.budget))
        if target < 12:
            return

        ei, ej = np.nonzero(np.triu(c == 1, k=1))
        ne = len(ei)
        if ne < target or ne > 24000:
            return
        degrees = np.bincount(
            np.concatenate((ei, ej)), minlength=n)
        if degrees[r] < 2 or np.count_nonzero(degrees >= 2) < target:
            return

        # Peel vertices that cannot participate in any unit-edge cycle.
        neighbors = [set() for _ in range(n)]
        for i, j in zip(ei.tolist(), ej.tolist()):
            neighbors[i].add(j)
            neighbors[j].add(i)
        alive = [True] * n
        queue = [i for i in range(n) if len(neighbors[i]) < 2]
        while queue:
            i = queue.pop()
            if not alive[i]:
                continue
            alive[i] = False
            for j in neighbors[i]:
                neighbors[j].discard(i)
                if alive[j] and len(neighbors[j]) < 2:
                    queue.append(j)
        if not alive[r]:
            return

        # Only the depot component can contribute to a connected tour.
        component = {r}
        queue = [r]
        while queue:
            i = queue.pop()
            for j in neighbors[i]:
                if j not in component:
                    component.add(j)
                    queue.append(j)
        if len(component) < target:
            return

        enabled = np.zeros(n, dtype=bool)
        enabled[list(component)] = True
        keep = enabled[ei] & enabled[ej]
        ei = ei[keep]
        ej = ej[keep]
        ne = len(ei)
        if ne < target or time.monotonic() >= until - 0.5:
            return

        import highspy

        if time.monotonic() >= until - 0.4:
            return

        # Columns 0..n-1 select vertices; remaining columns select edges.
        # Fixing cardinality makes every connected candidate cost target.
        nc = n + ne
        model = highspy.Highs()
        model.setOptionValue("output_flag", False)
        model.setOptionValue("threads", 2)
        model.setOptionValue("random_seed", 19980317)
        model.setOptionValue("mip_rel_gap", 0.00015)
        model.setOptionValue("presolve", "on")

        lower = np.zeros(nc, dtype=np.float64)
        upper = np.ones(nc, dtype=np.float64)
        upper[:n] = enabled.astype(np.float64)
        lower[r] = 1.0
        model.addVars(nc, lower, upper)

        cols = np.arange(nc, dtype=np.int32)
        objective = np.zeros(nc, dtype=np.float64)
        objective[:n] = -self.pf
        model.changeColsCost(nc, cols, objective)
        model.changeColsIntegrality(
            nc, cols,
            np.full(nc, int(highspy.HighsVarType.kInteger),
                    dtype=np.uint8))

        # Degree equations plus the construction cardinality.
        incident = [[] for _ in range(n)]
        for e, (i, j) in enumerate(zip(ei.tolist(), ej.tolist())):
            incident[i].append(n + e)
            incident[j].append(n + e)

        starts = []
        indices = []
        coeffs = []
        for i in range(n):
            starts.append(len(indices))
            indices.append(i)
            coeffs.append(-2.0)
            indices.extend(incident[i])
            coeffs.extend([1.0] * len(incident[i]))
        starts.append(len(indices))
        indices.extend(range(n))
        coeffs.extend([1.0] * n)

        rhs = np.zeros(n + 1, dtype=np.float64)
        rhs[-1] = float(target)
        model.addRows(
            n + 1, rhs, rhs, len(indices),
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(coeffs, dtype=np.float64))

        known_cuts = set()
        for attempt in range(32):
            remaining = until - time.monotonic()
            if remaining <= 0.22 or self.expired():
                return

            # Leave room for extracting and validating the latest incumbent.
            model.setOptionValue("time_limit", max(0.05, remaining - 0.15))
            model.run()
            if self.expired():
                return

            sol = model.getSolution()
            if not sol.value_valid:
                return
            x = np.asarray(sol.col_value, dtype=np.float64)
            if len(x) != nc or not np.isfinite(x).all():
                return
            if np.max(np.abs(x - np.rint(x))) > 1e-5:
                return

            chosen = np.flatnonzero(x[n:] > 0.5)
            if len(chosen) != target:
                return

            adj = [[] for _ in range(n)]
            for e in chosen:
                i, j = int(ei[e]), int(ej[e])
                adj[i].append(j)
                adj[j].append(i)
            selected = {i for i in range(n) if adj[i]}
            if (r not in selected or len(selected) != target or
                    any(len(adj[i]) != 2 for i in selected)):
                return

            # Decompose the degree-two solution into its actual cycles.
            cycles = []
            unseen = selected.copy()
            while unseen:
                first = r if r in unseen else min(unseen)
                cycle = []
                previous = -1
                current = first
                while current in unseen:
                    unseen.remove(current)
                    cycle.append(current)
                    u, v = adj[current]
                    following = v if u == previous else u
                    previous, current = current, following
                if current != first or len(cycle) < 3:
                    return
                cycles.append(cycle)

            depot_cycle = cycles[0]
            depot_value = sum(int(self.p[i]) for i in depot_cycle)
            self.retain(depot_cycle, depot_value, len(depot_cycle))

            if len(cycles) == 1:
                self.archive(depot_cycle, depot_value, target)
                return

            cover_value = sum(int(self.p[i]) for i in selected)
            if (cover_value > self.best.value and
                    time.monotonic() < until - 0.25):
                try:
                    patch_until = min(until - 0.15,
                                      time.monotonic() + 0.35)
                    self.patch_cycles(cycles, patch_until)
                except Exception:
                    pass

            if time.monotonic() >= until - 0.15:
                return

            # Every proper component has fewer than target vertices.
            # A connected target-city cycle cannot contain all its internal
            # cycle edges, even if its selected vertex set later changes.
            added = 0
            for cycle in cycles:
                if time.monotonic() >= until - 0.12:
                    return
                signature = frozenset(cycle)
                if signature in known_cuts:
                    continue
                known_cuts.add(signature)
                inside = np.zeros(n, dtype=bool)
                inside[cycle] = True
                internal = np.flatnonzero(inside[ei] & inside[ej])
                if len(internal) < len(cycle):
                    continue
                cut_cols = (internal + n).astype(np.int32)
                model.addRow(
                    -highspy.kHighsInf, float(len(cycle) - 1),
                    len(cut_cols), cut_cols,
                    np.ones(len(cut_cols), dtype=np.float64))
                added += 1
            if not added:
                return

    def expanded_cycle_search(self, until):
        """Restricted budgeted cycle MIP with incumbent-guided edge expansion."""
        if (not self.best.route or self.n < 80 or self.n > 1600 or
                time.monotonic() >= until - 1.0):
            return
        n, r, c = self.n, self.r, self.c
        if np.count_nonzero(c == 0) != n:
            return
        if self.budget < 12 or self.budget >= n:
            return

        import highspy

        if time.monotonic() >= until - 0.8:
            return

        incumbent = list(self.best.route)
        chosen_nodes = np.zeros(n, dtype=bool)
        chosen_nodes[incumbent] = True

        unit = c == 1
        degree = unit.sum(axis=1)
        unit_count = int(degree.sum()) // 2
        if unit_count < self.budget or unit_count > 22000:
            return

        # Estimate the prize threshold of an unconstrained budget-sized set.
        k = min(n - 1, max(2, int(self.budget) - 1))
        threshold = float(np.partition(self.pf, n - k)[n - k])
        attractive = self.pf >= max(1.0, threshold - 0.12 * self.scale)
        good_degree = unit[:, attractive].sum(axis=1)

        # Favor expensive links that unlock high-prize vertices whose
        # unit-edge neighborhoods are weak. Retain some alternative edges
        # between incumbent vertices to facilitate global reconnections.
        priority = self.pf.copy()
        priority += 0.20 * self.scale * np.maximum(0, 2 - good_degree)
        priority += 0.06 * self.scale * chosen_nodes
        priority[r] += self.scale

        edge_mask = np.triu(unit, k=1)
        extras = set()
        eligible = np.flatnonzero(
            (self.pf >= threshold - 0.15 * self.scale) | chosen_nodes)
        for count, ii in enumerate(eligible):
            if count % 32 == 0 and time.monotonic() >= until - 0.7:
                return
            i = int(ii)
            candidates = np.flatnonzero(
                (c[i] == 2) &
                ((self.pf >= threshold - 0.10 * self.scale) |
                 chosen_nodes))
            if not len(candidates):
                continue
            width = 4 if good_degree[i] < 2 else 2
            if i == r:
                width = 12
            width = min(width, len(candidates))
            scores = priority[candidates]
            top = np.argpartition(-scores, width - 1)[:width]
            for jj in candidates[top]:
                j = int(jj)
                extras.add((min(i, j), max(i, j)))

        for i, j in extras:
            edge_mask[i, j] = True

        # The supplied incumbent is always representable, even if it uses
        # edges outside the newly generated candidate set.
        previous_edges = set()
        for i, j in zip(incumbent, incumbent[1:] + incumbent[:1]):
            a, b = (i, j) if i < j else (j, i)
            previous_edges.add((a, b))
            edge_mask[a, b] = True

        ei, ej = np.nonzero(edge_mask)
        ne = len(ei)
        if ne < 3 or ne > 27000:
            return
        costs = c[ei, ej].astype(np.float64)
        nc = n + ne
        cols = np.arange(nc, dtype=np.int32)
        edge_cols = np.arange(n, nc, dtype=np.int32)
        ones = np.ones(nc, dtype=np.float64)

        model = highspy.Highs()
        model.setOptionValue("output_flag", False)
        model.setOptionValue("threads", 2)
        model.setOptionValue("random_seed", 19980318)
        model.setOptionValue("mip_rel_gap", 0.00001)
        model.setOptionValue("presolve", "on")

        lower = np.zeros(nc, dtype=np.float64)
        upper = np.ones(nc, dtype=np.float64)
        lower[r] = 1.0
        model.addVars(nc, lower, upper)

        obj = np.zeros(nc, dtype=np.float64)
        obj[:n] = -self.pf
        model.changeColsCost(nc, cols, obj)
        model.changeColsIntegrality(
            nc, cols,
            np.full(nc, int(highspy.HighsVarType.kInteger),
                    dtype=np.uint8))

        incident = [[] for _ in range(n)]
        edge_pairs = list(zip(ei.tolist(), ej.tolist()))
        edge_index = {}
        for e, (i, j) in enumerate(edge_pairs):
            incident[i].append(n + e)
            incident[j].append(n + e)
            edge_index[(i, j)] = n + e

        starts, indices, coeffs = [], [], []
        for i in range(n):
            starts.append(len(indices))
            indices.append(i)
            coeffs.append(-2.0)
            indices.extend(incident[i])
            coeffs.extend([1.0] * len(incident[i]))

        zero = np.zeros(n, dtype=np.float64)
        model.addRows(
            n, zero, zero, len(indices),
            np.asarray(starts, dtype=np.int32),
            np.asarray(indices, dtype=np.int32),
            np.asarray(coeffs, dtype=np.float64))

        model.addRow(
            -highspy.kHighsInf, float(self.budget), ne,
            edge_cols, costs)
        model.addRow(
            3.0, float(min(n, self.budget)), n,
            cols[:n], ones[:n])

        # The incumbent provides a feasible lower bound on prize.
        # This reduces the search for low-quality cycle covers.
        bound = self.best.value
        model.addRow(
            float(bound), highspy.kHighsInf, n,
            cols[:n], self.pf)

        # These inequalities are redundant for integer solutions but
        # substantially tighten fractional use of optional vertices.
        if ne <= 7000 and time.monotonic() < until - 1.0:
            row_count = 2 * ne
            starts_link = np.arange(0, 4 * ne, 2, dtype=np.int32)
            link_ids = np.empty(4 * ne, dtype=np.int32)
            link_ids[0::4] = edge_cols
            link_ids[1::4] = ei
            link_ids[2::4] = edge_cols
            link_ids[3::4] = ej
            link_vals = np.tile(
                np.asarray([1.0, -1.0], dtype=np.float64), row_count)
            model.addRows(
                row_count,
                np.full(row_count, -highspy.kHighsInf),
                np.zeros(row_count),
                len(link_ids), starts_link, link_ids, link_vals)

        def load_start(route):
            x = np.zeros(nc, dtype=np.float64)
            x[route] = 1.0
            for i, j in zip(route, route[1:] + route[:1]):
                key = (i, j) if i < j else (j, i)
                col = edge_index.get(key)
                if col is None:
                    return False
                x[col] = 1.0
            model.setSolution(nc, cols, x)
            return True

        try:
            load_start(incumbent)
        except Exception:
            pass

        known_cuts = set()
        for attempt in range(30):
            remaining = until - time.monotonic()
            if remaining <= 0.55 or self.expired():
                return

            # Short solves allow disconnected incumbents to be repaired and
            # cut off rather than spending the entire phase on one cover.
            slice_time = min(remaining - 0.35,
                             5.0 if attempt < 3 else 7.0)
            if slice_time < 0.1:
                return
            model.setOptionValue("time_limit", slice_time)
            model.run()
            if time.monotonic() >= until:
                return

            sol = model.getSolution()
            if not sol.value_valid:
                return
            x = np.asarray(sol.col_value, dtype=np.float64)
            if (len(x) != nc or not np.isfinite(x).all() or
                    np.max(np.abs(x - np.rint(x))) > 1e-5):
                return

            selected_edges = np.flatnonzero(x[n:] > 0.5)
            adj = [[] for _ in range(n)]
            for e in selected_edges:
                i, j = edge_pairs[int(e)]
                adj[i].append(j)
                adj[j].append(i)

            selected = {i for i in range(n) if adj[i]}
            if (r not in selected or len(selected) < 3 or
                    any(len(adj[i]) != 2 for i in selected)):
                return
            if int(costs[selected_edges].sum()) > self.budget:
                return

            unseen = selected.copy()
            cycles = []
            while unseen:
                first = r if r in unseen else min(unseen)
                path = []
                prev, cur = -1, first
                while cur in unseen:
                    unseen.remove(cur)
                    path.append(cur)
                    a, b = adj[cur]
                    nxt = b if a == prev else a
                    prev, cur = cur, nxt
                if cur != first or len(path) < 3:
                    return
                cycles.append(path)

            depot_cycle = cycles[0]
            value, length = self.evaluate(depot_cycle)
            self.retain(depot_cycle, value, length)

            if len(cycles) == 1:
                self.archive(depot_cycle, value, length)
                if model.getModelStatus() == highspy.HighsModelStatus.kOptimal:
                    return
                # A time-limited solve may only have recovered the start.
                # Tighten the prize requirement and search for improvement.
                if time.monotonic() >= until - 0.7:
                    return
                new_bound = self.best.value + 1
                if new_bound <= bound:
                    return
                bound = new_bound
                model.addRow(float(bound), highspy.kHighsInf,
                             n, cols[:n], self.pf)
                continue

            cover_value = sum(int(self.p[i]) for i in selected)
            if cover_value > self.best.value:
                try:
                    self.patch_cycles(
                        cycles, min(until - 0.25,
                                    time.monotonic() + 0.45))
                except Exception:
                    pass

            if time.monotonic() >= until - 0.4:
                return

            # For a nondepot component S and any k in S:
            # sum(x[E(S)]) <= sum(y[S]) - y[k].
            # Unlike a fixed-cardinality cut, this remains valid when
            # vertices are dropped from or added to the solution.
            added = 0
            for cycle in cycles[1:]:
                if time.monotonic() >= until - 0.3:
                    return
                signature = frozenset(cycle)
                if signature in known_cuts:
                    continue
                known_cuts.add(signature)
                inside = np.zeros(n, dtype=bool)
                inside[cycle] = True
                internal = np.flatnonzero(inside[ei] & inside[ej])
                internal_cols = (internal + n).astype(np.int32)
                anchors = sorted(
                    cycle, key=lambda i: int(self.p[i]), reverse=True)

                for anchor in anchors[:min(3, len(anchors))]:
                    others = np.asarray(
                        [i for i in cycle if i != anchor],
                        dtype=np.int32)
                    cut_cols = np.concatenate((internal_cols, others))
                    cut_vals = np.concatenate((
                        np.ones(len(internal_cols)),
                        -np.ones(len(others))))
                    model.addRow(
                        -highspy.kHighsInf, 0.0, len(cut_cols),
                        cut_cols, cut_vals)
                    added += 1

            if not added:
                return

            if self.best.value >= bound:
                try:
                    load_start(list(self.best.route))
                except Exception:
                    pass

    def run(self, seeds):
        if not self.best.route or self.expired():
            return
        if self.best.value == self.total:
            return
        if not seeds:
            seeds = [self.best.route]
        initial = list(seeds[0])
        value, length = self.evaluate(initial)
        initial, value, length = self.insert(initial, value, length)
        self.retain(initial, value, length)
        self.archive(initial, value, length)
        if self.expired() or self.best.value == self.total:
            return
        try:
            self.near = _neighbors(self.c, self.p, self.stop)
        except Exception:
            self.near = None

        initial, value, length = self.descend(
            initial, value, length, rounds=5, heavy=True)
        self.archive(initial, value, length)
        if self.expired() or self.best.value == self.total:
            return

        # Supplement greedy construction with a sparse prize-driven cycle.
        # The validated greedy incumbent remains available throughout.
        remaining = self.stop - time.monotonic()
        if remaining > 8.0 and 80 <= self.n <= 1600:
            warm_until = min(
                self.stop - 1.0,
                time.monotonic() + min(13.0, 0.26 * remaining))
            previous_value = self.best.value
            try:
                self.unit_cycle_warmstart(warm_until)
            except Exception:
                pass

            if self.expired() or self.best.value == self.total:
                return
            if self.best.value > previous_value:
                a = list(self.best.route)
                v, l = self.best.value, self.best.length
                self.archive(a, v, l)
                try:
                    a, v, l = self.descend(
                        a, v, l, rounds=3, heavy=True)
                    self.archive(a, v, l)
                except Exception:
                    pass

        # Reoptimize the sparse incumbent with selected non-unit edges.
        # Keep the existing heuristic search available even if HiGHS fails.
        remaining = self.stop - time.monotonic()
        if (remaining > 10.0 and 80 <= self.n <= 1600 and
                self.best.value < self.total):
            expanded_until = min(
                self.stop - 1.0,
                time.monotonic() + min(24.0, 0.60 * remaining))
            try:
                self.expanded_cycle_search(expanded_until)
            except Exception:
                pass

            if self.expired() or self.best.value == self.total:
                return

            a = list(self.best.route)
            v, l = self.best.value, self.best.length
            self.archive(a, v, l)
            try:
                a, v, l = self.descend(
                    a, v, l, rounds=3, heavy=True)
                self.archive(a, v, l)
            except Exception:
                pass

        # Several substantially different construction orders before the LNS.
        phase_end = time.monotonic() + 0.08 * max(0.0, self.stop - time.monotonic())
        for trial in range(1, min(15, max(5, len(seeds)))):
            if time.monotonic() >= phase_end or self.best.value == self.total:
                break
            seed = seeds[trial % len(seeds)]
            a = list(seed)
            v, l = self.evaluate(a)
            a, v, l = self.insert(a, v, l, mode=trial % 6,
                                  noise=0.12 + 0.04 * (trial % 5),
                                  until=phase_end)
            if self.expired():
                break
            if time.monotonic() < phase_end:
                a, v, l = self.descend(a, v, l, rounds=2)
            self.archive(a, v, l)

        current = list(self.best.route)
        cv, cl = self.best.value, self.best.length
        self.archive(current, cv, cl)
        stagnation = 0
        iteration = 0
        rewards = [1.0] * 6
        while not self.expired() and self.best.value < self.total:
            iteration += 1
            before = (self.best.value, -self.best.length)
            choice = self.rng.random()
            if choice < 0.42:
                base = list(self.best.route)
                bv, bl = self.best.value, self.best.length
            elif choice < 0.68 and self.elite:
                rank = int(self.rng.random() ** 2 * len(self.elite))
                entry = self.elite[rank]
                base = list(entry[2])
                bv, bl = entry[0], -entry[1]
            else:
                base = current.copy()
                bv, bl = cv, cl

            strategy = self.rng.choices(range(6), weights=rewards, k=1)[0]
            use_paths = (self.near is not None and len(base) >= 4 and
                         self.rng.random() < (0.90 if self.n <= 1200 else 0.35))
            if use_paths:
                depth = self.rng.randint(7, 18)
                width = 10 if self.n <= 800 else 6
                a, v, l = self.path_search(base, bv, bl, depth, width)
                if (v, -l) > (bv, -bl):
                    a, v, l = self.descend(a, v, l, rounds=2)
            elif iteration % 37 == 0 and len(seeds) > 1:
                a = list(seeds[self.rng.randrange(len(seeds))])
                v, l = self.evaluate(a)
                a, v, l = self.insert(a, v, l, self.rng.randrange(6),
                                      self.rng.uniform(0.12, 0.46))
                a, v, l = self.descend(a, v, l, rounds=3)
            else:
                strength = self.rng.choice(
                    (0.025, 0.045, 0.065, 0.10, 0.14, 0.20))
                if stagnation > 30:
                    strength *= self.rng.uniform(1.0, 1.9)
                if iteration % 19 == 0:
                    strength = self.rng.uniform(0.25, 0.43)
                strength = min(0.45, max(strength, 1.0 / len(base)))
                a = self.destroy(base, strength, strategy)
                v, l = self.evaluate(a)
                if len(a) >= 4:
                    a, l = self.two_opt(a, l, 7)
                    if self.rng.random() < 0.4:
                        a, l = self.relocate(a, l, 1, 2)
                if l > self.budget:
                    a, v, l = self.repair_budget(a, v, l)
                if l > self.budget:
                    stagnation += 1
                    continue

                mode = self.rng.choices(
                    range(6), weights=(35, 15, 18, 12, 6, 14), k=1)[0]
                noise = self.rng.uniform(0.03, 0.35)
                bias = None
                if self.elite and self.rng.random() < 0.18:
                    other = self.elite[self.rng.randrange(len(self.elite))][2]
                    bias = np.ones(self.n)
                    bias[list(other)] = self.rng.uniform(1.08, 1.35)
                a, v, l = self.insert(a, v, l, mode, noise, bias=bias)
                if len(a) < 3:
                    continue
                a, v, l = self.descend(
                    a, v, l, rounds=3, heavy=(iteration % 11 == 0))

            if self.expired():
                break
            if len(a) < 3 or l > self.budget:
                continue
            self.retain(a, v, l)
            self.archive(a, v, l)
            after = (self.best.value, -self.best.length)
            if after > before:
                stagnation = 0
                if not use_paths:
                    rewards[strategy] = min(5.0, rewards[strategy] * 1.15 + 0.2)
            else:
                stagnation += 1
                if not use_paths:
                    rewards[strategy] = max(0.45, rewards[strategy] * 0.985)

            improvement = (v, -l) > (cv, -cl)
            tolerance = self.scale * (0.25 + min(2.0, stagnation / 80.0))
            if improvement or (
                    v >= self.best.value - max(2.0 * self.scale,
                                               0.025 * self.best.value)
                    and self.rng.random() < 0.12 * math.exp(
                        min(0.0, (v - cv) / max(1.0, tolerance)))):
                current, cv, cl = a, v, l
            if stagnation and stagnation % 24 == 0:
                current = list(self.best.route)
                cv, cl = self.best.value, self.best.length


def _small_exact(c, p, r, budget, best, stop):
    """Optional bounded enumeration with subset/endpoint dominance.

    Shortest distances are lower bounds only. All decisions still use original
    costs, and partial paths are never rejected on a direct-return assumption.
    """
    n = len(c)
    if n > 28 or n < 3 or time.monotonic() >= stop:
        return False
    d = c.astype(np.int64)
    for k in range(n):
        if time.monotonic() >= stop:
            return False
        np.minimum(d, d[:, k, None] + d[k, None, :], out=d)
    ids = [i for i in range(n) if i != r and 2 * int(d[r, i]) <= budget]
    if len(ids) < 2:
        return True
    if len(ids) > 23:
        # For many potentially selectable cities only attempt tight budgets.
        positive = c[c > 0]
        if not len(positive) or budget > 8 * float(np.median(positive)):
            return False

    ids.sort(key=lambda i: (-int(p[i]) / max(1, int(d[r, i])), i))
    size = len(ids)
    costs = c.tolist()
    distances = d.tolist()
    prizes = list(map(int, p))
    all_mask = (1 << size) - 1
    options = []
    for u in range(n):
        order = list(range(size))
        order.sort(key=lambda j: (
            -prizes[ids[j]] / max(0.4, costs[u][ids[j]]),
            costs[u][ids[j]], ids[j]))
        options.append(order)

    # A lower bound on each additional vertex's incident cost.
    incident = []
    for v in ids:
        vals = sorted(costs[v][u] for u in range(n) if u != v)
        incident.append(vals[0] + vals[1])
    ratio_order = sorted(range(size), key=lambda j: (
        -prizes[ids[j]] / max(0.1, incident[j]), j))
    root_edges = sorted(costs[r][u] for u in range(n) if u != r)
    base_incident = root_edges[0] + root_edges[1]
    table = {}
    route = [r]
    count = 0
    aborted = False
    full_prize = sum(prizes[i] for i in ids) + prizes[r]

    def visit(u, mask, length, value, used_weight):
        nonlocal count, aborted
        count += 1
        if count & 511 == 0:
            if time.monotonic() >= stop or len(table) >= 420000:
                aborted = True
                return
        if aborted or best.value >= full_prize:
            return
        key = mask * n + u
        previous = table.get(key)
        if previous is not None and previous <= length:
            return
        table[key] = length
        if len(route) >= 3:
            closed = length + costs[u][r]
            if closed <= budget and (
                    value > best.value or
                    (value == best.value and closed < best.length)):
                best.save(route, value, closed)

        capacity = 2 * budget - used_weight
        if capacity < 0:
            return
        bound = value
        remaining = capacity
        for j in ratio_order:
            bit = 1 << j
            if mask & bit:
                continue
            weight = incident[j]
            gain = prizes[ids[j]]
            if weight <= remaining:
                remaining -= weight
                bound += gain
            else:
                bound += (remaining * gain + weight - 1) // weight
                break
        if bound <= best.value:
            return
        available = all_mask ^ mask
        for j in options[u]:
            bit = 1 << j
            if not available & bit:
                continue
            v = ids[j]
            new = length + costs[u][v]
            if new + distances[v][r] > budget:
                continue
            w = used_weight + incident[j]
            if w > 2 * budget:
                continue
            route.append(v)
            visit(v, mask | bit, new, value + prizes[v], w)
            route.pop()
            if aborted or best.value >= full_prize:
                return

    visit(r, 0, 0, prizes[r], base_incident)
    return not aborted
# EVOLVE-BLOCK-END


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)
    stop = deadline - 0.18
    empty = {
        "objective_value": 0.0,
        "visited_nodes": [],
        "edges": [],
        "tour": [],
    }
    best = None
    try:
        n = int(instance["n"])
        r = int(instance["depot"]) - 1
        budget = int(instance["t0"])
        if n < 3 or not 0 <= r < n:
            return empty
        best = _Incumbent(instance, r, budget)
    except Exception:
        return empty

    try:
        _early_seed(instance, r, budget, best, stop)
    except Exception:
        pass

    c = None
    p = None
    try:
        if time.monotonic() < stop:
            prizes = [int(instance["prizes"][str(i + 1)]) for i in range(n)]
            p = np.asarray(prizes, dtype=np.int64)
            c = _read_costs(instance, stop)
    except Exception:
        c = None

    seeds = []
    safe = False
    if c is not None and p is not None and time.monotonic() < stop:
        try:
            maximum = int(c.max())
            safe = (maximum <= (2**61 - 1) // max(n, 4)
                    and sum(map(int, p)) <= 2**61 - 1
                    and budget <= 2**61 - 1)
            if safe:
                seeds = _triangle_seeds(c, p, r, budget, stop, best)
        except Exception:
            pass

        if not best.route and time.monotonic() < stop:
            try:
                _minimum_depot_cycle(c, r, budget, stop, best)
            except Exception:
                pass

        if safe and best.route and time.monotonic() < stop:
            try:
                if not seeds:
                    seeds = [best.route]
                search = _Search(c, p, r, budget, best, stop)
                # Obtain the constructive baseline before optional exact work.
                initial = list(seeds[0])
                value, length = search.evaluate(initial)
                initial, value, length = search.insert(
                    initial, value, length,
                    until=min(stop, time.monotonic() +
                              max(0.05, 0.10 * (stop - time.monotonic()))))
                search.retain(initial, value, length)
                search.archive(initial, value, length)
            except Exception:
                search = None

            proven = False
            if n <= 28 and time.monotonic() < stop:
                try:
                    remaining = stop - time.monotonic()
                    exact_stop = min(stop, time.monotonic() +
                                     min(8.0, remaining * 0.35))
                    proven = _small_exact(c, p, r, budget, best, exact_stop)
                except Exception:
                    proven = False

            if not proven and time.monotonic() < stop:
                try:
                    if search is None:
                        search = _Search(c, p, r, budget, best, stop)
                    search.run(seeds)
                except Exception:
                    pass

    try:
        if best.route:
            validated = _validate(instance, best.route)
            if validated is not None:
                return validated
        if best.answer is not None:
            return best.answer
    except Exception:
        if best is not None and best.answer is not None:
            return best.answer
    return empty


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
