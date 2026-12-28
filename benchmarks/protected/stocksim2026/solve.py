def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

def generate_cuts(instance):
    return []

import time
import math
import random
import heapq
from itertools import accumulate


class _StopSearch(Exception):
    pass


class _InvalidPlan(Exception):
    pass


class _StockProblem:
    def __init__(self, data, deadline):
        self.deadline = deadline
        self.T = int(data["days"])
        self.B = (1 << self.T) - 1
        self.items = data["items"]
        self.N = len(self.items)
        self.I = range(self.N)
        self.C = int(data["cold_capacity"])
        self.rc = list(data["regular_capacity"])
        self.ec = list(data["express_capacity"])
        self.quota = min(self.T, int(data["express_days"]))
        self.efee = int(data["express_fee"])
        self.dem = data["demand"]

        self.initial = tuple(tuple(it["initial"]) for it in self.items)
        self.H = [len(x) for x in self.initial]
        self.pack = [it["pack"] for it in self.items]
        self.vol = [it["volume"] for it in self.items]
        self.pv = [p * v for p, v in zip(self.pack, self.vol)]
        self.lead = [it["lead"] for it in self.items]
        self.minimum = [max(1, it["minimum"]) for it in self.items]
        self.reg = [it["regular"] for it in self.items]
        self.exp = [it["express"] for it in self.items]
        self.hold = [it["hold"] for it in self.items]
        self.waste = [it["expire"] for it in self.items]
        self.lost = [it["lost"] for it in self.items]
        self.supplier = [it["supplier"] for it in self.items]

        suppliers = data["suppliers"]
        self.S = len(suppliers)
        self.fee = [s["fee"] for s in suppliers]
        self.threshold = [max(1, s["threshold"]) for s in suppliers]
        self.rebate = [s["rebate"] for s in suppliers]
        self.groups = [[] for _ in suppliers]
        for i in self.I:
            self.groups[self.supplier[i]].append(i)
        self.active_suppliers = [s for s in range(self.S) if self.groups[s]]

        self.depth = [(b + 1).bit_length() - 1 for b in range(self.B)]
        self.weight = [1 << (self.T - t) for t in range(self.T)]
        self.ur = []
        self.ue = []
        for t in range(self.T):
            r = []
            e = []
            for i in self.I:
                u = min(self.C, self.rc[t]) // self.pv[i]
                r.append(
                    u if t + self.lead[i] < self.T
                    and u >= self.minimum[i] else 0
                )
                e.append(
                    min(self.C, self.ec[t]) // self.pv[i]
                    if self.quota else 0
                )
            self.ur.append(r)
            self.ue.append(e)

        self.unit_bound = [self.C // v for v in self.vol]
        self.maxlead = min(self.T, max(self.lead, default=1))
        self.zeros = (0,) * self.N
        self.R = [[0] * self.N for _ in range(self.B)]
        self.E = [[0] * self.N for _ in range(self.B)]
        self.best = None
        self.cache = {}
        self.sim_time = 0.01
        self.reserve = 0.35
        self.baseline_cost = None
        self.baseline_mode = False

    def check(self, limit=None):
        if not self.baseline_mode:
            if time.monotonic() >= (self.deadline if limit is None else limit):
                raise _StopSearch

    def due(self, b, t, i, R, patch=None):
        lead = self.lead[i]
        if lead > t:
            return 0
        ancestor = ((b + 1) >> lead) - 1
        if patch is not None and ancestor in patch:
            return patch[ancestor][0][i]
        return R[ancestor][i]

    def receipts(self, b, t, R, patch=None):
        return tuple(self.due(b, t, i, R, patch) for i in self.I)

    def advance(self, lots, fresh, demand, terminal=False):
        next_lots = []
        cost = 0
        pressure = 0
        for i in self.I:
            if not (i & 31):
                self.check()
            row = list(lots[i])
            row[-1] += fresh[i] * self.pack[i]
            left = demand[i]

            for k in range(len(row)):
                if not (k & 63):
                    self.check()
                if not left:
                    break
                take = min(left, row[k])
                row[k] -= take
                left -= take

            discarded = row[0]
            survivors = sum(row) - discarded
            loss = self.lost[i] * left
            spoil = self.waste[i] * (
                discarded + (survivors if terminal else 0)
            )
            cost += loss + spoil + self.hold[i] * survivors
            pressure += loss + spoil

            if not terminal:
                next_lots.append(tuple(row[1:]) + (0,))

        return tuple(next_lots), cost, pressure

    def replay(self, R, E, root=0, incoming=None, patch=None,
               collect=False, builder=None, limit=None):
        """Independent chronological tree replay using oldest-first depletion."""
        if type(R) is not list or type(E) is not list:
            raise _InvalidPlan
        if len(R) != self.B or len(E) != self.B:
            raise _InvalidPlan
        if incoming is None:
            incoming = (self.initial, 0)

        records = {}
        stack = [(root, incoming[0], incoming[1])]
        total = 0

        while stack:
            self.check(limit)
            b, lots, used = stack.pop()
            t = self.depth[b]
            w = self.weight[t]

            if builder is not None:
                builder(b, t, lots, used, R, E)

            if patch is not None and b in patch:
                r, e = patch[b]
            else:
                r, e = R[b], E[b]

            if (type(r) is not list or type(e) is not list
                    or len(r) != self.N or len(e) != self.N):
                raise _InvalidPlan

            rv = 0
            ev = 0
            occupied = 0
            ordercost = 0
            counts = {}
            fresh = []

            for i in self.I:
                if not (i & 31):
                    self.check(limit)
                q, f = r[i], e[i]
                if type(q) is not int or type(f) is not int or q < 0 or f < 0:
                    raise _InvalidPlan

                if q:
                    if q < self.minimum[i] or t + self.lead[i] >= self.T:
                        raise _InvalidPlan
                    s = self.supplier[i]
                    counts[s] = counts.get(s, 0) + q
                    rv += self.pv[i] * q
                    ordercost += self.reg[i] * q

                if f:
                    ev += self.pv[i] * f
                    ordercost += self.exp[i] * f

                arriving = f + self.due(b, t, i, R, patch)
                fresh.append(arriving)
                occupied += self.vol[i] * (
                    sum(lots[i]) + arriving * self.pack[i]
                )

            if rv > self.rc[t] or ev > self.ec[t] or occupied > self.C:
                raise _InvalidPlan

            next_used = used + int(any(e))
            if next_used > self.quota:
                raise _InvalidPlan

            for s, q in counts.items():
                self.check(limit)
                ordercost += self.fee[s]
                if q >= self.threshold[s]:
                    ordercost -= q * self.rebate[s]

            if any(e):
                ordercost += self.efee

            local = w * ordercost
            pressure = 0
            terminal = t + 1 == self.T

            for j in (0, 1):
                self.check(limit)
                edge = 2 * b + j
                child_lots, cost, loss = self.advance(
                    lots, fresh, self.dem[edge], terminal
                )
                local += (w >> 1) * cost
                pressure += (w >> 1) * loss
                if not terminal:
                    stack.append((edge + 1, child_lots, next_used))

            total += local
            if collect:
                records[b] = [
                    lots, used, local, pressure, local, pressure
                ]

        if collect:
            for b in reversed(records):
                self.check(limit)
                if b != root:
                    par = (b - 1) >> 1
                    records[par][4] += records[b][4]
                    records[par][5] += records[b][5]

        return total, records

    def baseline(self):
        before = time.monotonic()
        self.baseline_mode = True
        try:
            total, records = self.replay(self.R, self.E, collect=True)
        finally:
            self.baseline_mode = False

        self.best = total
        self.baseline_cost = total
        self.cache = records
        self.sim_time = max(0.001, time.monotonic() - before)
        self.reserve = max(0.35, 1.8 * self.sim_time + 0.15)

    def commit_full(self, R, E, cost, records):
        if cost < self.best:
            self.R, self.E, self.best, self.cache = R, E, cost, records
            return True
        return False

    def commit_patch(self, root, patch):
        incoming = self.cache[root][:2]
        old = self.cache[root][4]
        total, records = self.replay(
            self.R, self.E, root, incoming, patch, collect=True
        )
        if total >= old:
            return False

        delta = total - old
        dp = records[root][5] - self.cache[root][5]
        ancestor_updates = []
        b = root

        while b:
            self.check()
            b = (b - 1) >> 1
            rec = self.cache[b].copy()
            rec[4] += delta
            rec[5] += dp
            ancestor_updates.append((b, rec))

        self.check()

        # Install only independently replayed, strictly improving decisions.
        # No deadline exception can interrupt this short commit section.
        for b, (r, e) in patch.items():
            self.R[b] = r
            self.E[b] = e
        self.cache.update(records)
        self.cache.update(ancestor_updates)
        self.best += delta
        return True

    def result(self):
        if time.monotonic() + 1.3 * self.sim_time + 0.05 < self.deadline:
            try:
                value, _ = self.replay(self.R, self.E)
                self.best = value
            except _StopSearch:
                pass
            except Exception:
                return {
                    "regular": [[0] * self.N for _ in range(self.B)],
                    "express": [[0] * self.N for _ in range(self.B)],
                    "objective_value": int(self.baseline_cost),
                }

        return {
            "regular": self.R,
            "express": self.E,
            "objective_value": int(self.best),
        }


# EVOLVE-BLOCK-START

class _ProjectedRollout:
    """Price immediate and delayed replenishment against projected FIFO demand."""

    def __init__(self, p, limit, variant):
        self.p = p
        self.limit = limit
        self.variant = variant
        self.rng = random.Random(78431 + 137 * variant)
        self.future = (0.43, 0.72, 0.25, 0.60, 0.88, 0.51)[variant % 6]
        self.scarcity = (0.23, 0.42, 0.08, 0.30, 0.55, 0.15)[variant % 6]
        self.power = (0.78, 0.95, 0.60, 0.83, 0.70, 1.0)[variant % 6]

    def check(self):
        self.p.check(self.limit)

    def project(self, b, t, lots, R, e, horizon):
        p = self.p
        levels = []
        room = []
        states = [(b, lots)]
        for h in range(horizon + 1):
            self.check()
            layer = []
            nxt = []
            free = p.C
            for d, inv in states:
                self.check()
                arr = p.receipts(d, t + h, R)
                if not h:
                    arr = tuple(x + y for x, y in zip(arr, e))
                stock = tuple(
                    sum(row) + a * k
                    for row, a, k in zip(inv, arr, p.pack)
                )
                free = min(free, p.C - sum(
                    x * v for x, v in zip(stock, p.vol)
                ))
                layer.append((d, inv, stock))
                if h < horizon:
                    for edge in (2 * d, 2 * d + 1):
                        after = p.advance(inv, arr, p.dem[edge])[0]
                        nxt.append((edge + 1, after))
            levels.append(layer)
            room.append(free)
            states = nxt
        return levels, room

    def options(self, i, layer, day, upper, mn, price, threshold):
        p = self.p
        if upper < mn:
            return []
        pk = p.pack[i]
        needs = []
        carry = p.H[i] > 1 and day + 1 < p.T
        for d, inv, stock in layer:
            self.check()
            x = stock[i]
            for edge in (2 * d, 2 * d + 1):
                demand = p.dem[edge][i]
                short = max(0, demand - x)
                f1 = f2 = 0
                if carry:
                    expired = max(0, inv[i][0] - demand)
                    left = max(0, x - demand) - expired
                    child = edge + 1
                    f1 = max(0, p.dem[2 * child][i] - left)
                    f2 = max(0, p.dem[2 * child + 1][i] - left)
                needs.append((short, f1, f2))

        if upper - mn <= 14:
            quantities = range(mn, upper + 1)
        else:
            qs = {mn, mn + 1, upper, threshold, threshold - 1}
            for short, a, c in needs:
                for amount in (short, short + a, short + c):
                    q = amount // pk
                    qs.update((q, q + 1))
            quantities = sorted(q for q in qs if mn <= q <= upper)

        out = []
        for q in quantities:
            self.check()
            units = q * pk
            total = 0.0
            for short, a, c in needs:
                sold = min(short, units)
                left = units - sold
                total += sold * p.lost[i]
                if p.H[i] > 1:
                    total -= left * p.hold[i]
                if carry:
                    next_sale = 0.5 * (min(a, left) + min(c, left))
                    total += self.future * next_sale * p.lost[i]
                    total -= p.waste[i] * max(
                        0.0, left - self.future * next_sale
                    )
                else:
                    total -= left * p.waste[i]
            out.append((q, total / len(needs) - price * q))
        return out

    def choose(self, t, levels, room, express, used):
        p = self.p
        row = [0] * p.N
        capacity = p.ec[t] if express else p.rc[t]
        if not capacity or express and used >= p.quota:
            return row

        menus = {}
        spans = {}
        for i in p.I:
            self.check()
            lead = 0 if express else p.lead[i]
            upper = p.ue[t][i] if express else p.ur[t][i]
            mn = 1 if express else p.minimum[i]
            if not upper or lead >= len(levels):
                continue
            end = min(len(room), lead + p.H[i])
            upper = min(upper, min(room[lead:end]) // p.pv[i])
            if upper < mn:
                continue
            s = p.supplier[i]
            opts = self.options(
                i, levels[lead], t + lead, upper, mn,
                p.exp[i] if express else p.reg[i],
                0 if express else p.threshold[s]
            )
            if opts:
                menus[i] = opts
                spans[i] = (lead, end)

        if not menus:
            return row

        groups = [list(menus)] if express else [
            [i for i in p.groups[s] if i in menus]
            for s in p.active_suppliers
        ]
        groups = [g for g in groups if g]
        space = room.copy()
        total_gain = 0.0

        while groups and capacity:
            self.check()
            best = None
            for index, group in enumerate(groups):
                self.check()
                s = p.supplier[group[0]]
                fee = 0 if express else p.fee[s]
                rebate = 0 if express else p.rebate[s]
                threshold = 1 if express else p.threshold[s]

                for discounted in ((False, True) if rebate else (False,)):
                    chosen = {}
                    residual = space.copy()
                    volume = count = 0
                    gain = 0.0
                    while True:
                        self.check()
                        move = None
                        for i in group:
                            a, z = spans[i]
                            oldq, oldgain = chosen.get(i, (0, 0.0))
                            extra = min(
                                capacity - volume, min(residual[a:z])
                            ) // p.pv[i]
                            if extra <= 0:
                                continue
                            for q, g in menus[i]:
                                if q <= oldq or q - oldq > extra:
                                    continue
                                dv = (q - oldq) * p.pv[i]
                                value = g - oldgain
                                if discounted:
                                    value += rebate * (q - oldq)
                                    if count < threshold <= count + q - oldq:
                                        value += rebate * count
                                if value <= 0 and (
                                    not discounted or count >= threshold
                                ):
                                    continue
                                score = value / (dv ** self.power)
                                if self.variant >= 3:
                                    score *= self.rng.uniform(0.92, 1.08)
                                candidate = (score, value, i, q, g, dv)
                                if move is None or candidate > move:
                                    move = candidate
                        if move is None:
                            break
                        _, _, i, q, g, dv = move
                        oq, og = chosen.get(i, (0, 0.0))
                        count += q - oq
                        gain += g - og
                        volume += dv
                        chosen[i] = (q, g)
                        a, z = spans[i]
                        for h in range(a, z):
                            residual[h] -= dv

                    if not count or discounted and count < threshold:
                        continue
                    gain -= fee
                    if count >= threshold:
                        gain += count * rebate
                    if gain <= 0:
                        continue
                    score = gain / (volume ** self.power)
                    if self.variant >= 3:
                        score *= self.rng.uniform(0.95, 1.05)
                    if best is None or score > best[0]:
                        best = (score, index, chosen, residual, volume, gain)

            if best is None:
                break
            _, index, chosen, space, volume, gain = best
            for i, (q, _) in chosen.items():
                row[i] = q
            total_gain += gain
            capacity -= volume
            groups.pop(index)

        if express:
            available = p.quota - used
            remaining = p.T - t
            option_value = self.scarcity * max(
                0.0, 1.0 - available / remaining
            ) * sum(
                max(0, p.pack[i] * p.lost[i] - p.exp[i])
                for i in p.I
            )
            if total_gain <= p.efee + option_value:
                return [0] * p.N
        return row

    def node(self, b, t, lots, used, R, E):
        self.check()
        p = self.p
        reg = any(p.ur[t])
        exp = used < p.quota and any(p.ue[t])
        if not reg and not exp:
            return
        horizon = min(p.T - t - 1, p.maxlead, 5)
        levels, room = self.project(b, t, lots, R, p.zeros, horizon)
        if exp:
            E[b] = self.choose(t, levels, room, True, used)
            if reg and any(E[b]):
                levels, room = self.project(
                    b, t, lots, R, E[b], horizon
                )
        if reg:
            R[b] = self.choose(t, levels, room, False, used)

    def run(self):
        p = self.p
        R = [[0] * p.N for _ in range(p.B)]
        E = [[0] * p.N for _ in range(p.B)]
        val, records = p.replay(
            R, E, collect=True, builder=self.node, limit=self.limit
        )
        return p.commit_full(R, E, val, records)


def _last_day(p, limit):
    """Sparse terminal express knapsack, with independently replayed commits."""
    if not p.quota:
        return
    t = p.T - 1
    for b in range((1 << t) - 1, p.B):
        p.check(limit)
        lots, used = p.cache[b][:2]
        if used >= p.quota:
            continue
        stocks = [
            sum(lots[i]) + p.due(b, t, i, p.R) * p.pack[i]
            for i in p.I
        ]
        cap = min(
            p.ec[t], p.C - sum(x * v for x, v in zip(stocks, p.vol))
        )
        if cap <= 0:
            continue

        frontier = {0: (0, ())}
        for i in p.I:
            p.check(limit)
            needs = [
                max(0, p.dem[2 * b + j][i] - stocks[i])
                for j in (0, 1)
            ]
            pk = p.pack[i]
            upper = min(p.ue[t][i], cap // p.pv[i])
            if min(p.exp[i], p.hold[i], p.waste[i]) >= 0:
                upper = min(upper, (max(needs) + pk - 1) // pk)
            if upper <= 80:
                quantities = range(1, upper + 1)
            else:
                quantities = sorted({
                    q for d in needs
                    for q in (1, d // pk, d // pk + 1, upper)
                    if 0 < q <= upper
                })
            opts = [(0, 0, 0)]
            for q in quantities:
                p.check(limit)
                sold = sum(min(q * pk, d) for d in needs)
                left = 2 * q * pk - sold
                profit = (
                    sold * p.lost[i] - 2 * q * p.exp[i]
                    - left * (
                        p.waste[i] + (p.hold[i] if p.H[i] > 1 else 0)
                    )
                )
                if profit > 0:
                    opts.append((q * p.pv[i], profit, q))
            nxt = {}
            for volume, (gain, orders) in frontier.items():
                p.check(limit)
                for dv, dg, q in opts:
                    nv = volume + dv
                    if nv <= cap:
                        ng = gain + dg
                        if nv not in nxt or ng > nxt[nv][0]:
                            nxt[nv] = (ng, orders + (q,))
            frontier = {}
            record = -1
            for volume in sorted(nxt):
                if nxt[volume][0] > record:
                    frontier[volume] = nxt[volume]
                    record = nxt[volume][0]
            if len(frontier) > 1000:
                keys = sorted(frontier)
                stride = (len(keys) + 799) // 800
                frontier = {
                    k: frontier[k] for k in keys[::stride] + [keys[-1]]
                }

        gain, orders = max(frontier.values(), key=lambda x: x[0])
        row = list(orders) if gain > 2 * p.efee else [0] * p.N
        if row != p.E[b]:
            p.commit_patch(b, {b: (p.R[b], row)})


# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START

def _fifo(p, i, lots, q, demand, terminal):
    row = list(lots)
    row[-1] += q * p.pack[i]
    for k, x in enumerate(row):
        if not demand:
            break
        if x <= demand:
            demand -= x
            row[k] = 0
        else:
            row[k] -= demand
            demand = 0
            break
    alive = sum(row) - row[0]
    cost = (
        demand * p.lost[i] + alive * p.hold[i]
        + (row[0] + (alive if terminal else 0)) * p.waste[i]
    )
    return tuple(row[1:]) + (0,), cost


class _StockFlow:
    """Shared procurement constraints and cumulative-receipt FIFO model."""

    def __init__(self, p, cp, root, items, limit, seed):
        self.p = p
        self.cp = cp
        self.root = root
        self.items = tuple(sorted(items))
        self.selected = set(self.items)
        self.fixed = tuple(i for i in p.I if i not in self.selected)
        self.limit = limit
        self.seed = seed
        self.m = cp.CpModel()
        self.orders = {}
        self.nodes = []
        self.terms = []
        self.cutoff = 0
        self.variables = 0
        self.graph = False
        self.groups = {}
        for i in self.items:
            self.groups.setdefault(p.supplier[i], []).append(i)

    def check(self):
        self.p.check(self.limit)

    def var(self, lo, hi, old):
        if not lo <= old <= hi:
            raise _InvalidPlan
        if lo == hi:
            return int(lo)
        if max(abs(lo), abs(hi)) >= 1 << 57:
            raise OverflowError
        x = self.m.new_int_var(int(lo), int(hi), "")
        self.m.add_hint(x, int(old))
        self.variables += 1
        return x

    def bit(self, old):
        x = self.m.new_bool_var("")
        self.m.add_hint(x, int(bool(old)))
        self.variables += 1
        return x

    def cost(self, x, coeff, old):
        if coeff and not isinstance(x, int):
            self.terms.append(int(coeff) * x)
            self.cutoff += int(coeff) * int(old)

    def supplier(self, b, t, r, ub, rcap):
        p, m = self.p, self.m
        w = p.weight[t]
        for s, selected in self.groups.items():
            self.check()
            active = [i for i in selected if ub[i]]
            if not active:
                continue
            group = p.groups[s]
            fixed = sum(p.R[b][i] for i in group if i not in self.selected)
            old = sum(p.R[b][i] for i in group)
            maximum = fixed + min(
                sum(ub[i] for i in active),
                rcap // min(p.pv[i] for i in active)
            )
            q = fixed + sum(r[i] for i in active)
            if fixed:
                on = 1
            else:
                on = self.bit(old)
                m.add(q >= on)
                m.add(q <= maximum * on)
                for i in active:
                    m.add(r[i] <= ub[i] * on)
                self.cost(on, w * p.fee[s], int(old > 0))
            K = p.threshold[s]
            if not p.rebate[s] or maximum < K:
                continue
            if fixed >= K or K == 1:
                self.cost(q, -w * p.rebate[s], old)
            else:
                disc = self.bit(old >= K)
                high = self.var(0, maximum, old if old >= K else 0)
                m.add(high >= K * disc)
                m.add(high <= maximum * disc)
                m.add(q - high >= on - disc)
                m.add(q - high <= (K - 1) * (on - disc))
                m.add(disc <= on)
                m.add(q <= (K - 1) * on + (maximum - K + 1) * disc)
                self.cost(high, -w * p.rebate[s], old if old >= K else 0)

    def domains(self, b, t, i, ur, ue):
        return None, None

    def procurement(self, b, t, quota, quota_hint):
        p, m = self.p, self.m
        oldr, olde = p.R[b], p.E[b]
        lots = p.cache[b][0]
        rv = ev = occupied = 0
        for i in self.fixed:
            self.check()
            rv += oldr[i] * p.pv[i]
            ev += olde[i] * p.pv[i]
            occupied += (
                sum(lots[i]) * p.vol[i]
                + (olde[i] + p.due(b, t, i, p.R)) * p.pv[i]
            )
        rcap, ecap = p.rc[t] - rv, p.ec[t] - ev
        space = p.C - occupied
        w = p.weight[t]
        r, e, ub, eu = {}, {}, {}, {}
        rterms, eterms = [], []
        for i in self.items:
            self.check()
            ur = min(p.ur[t][i], rcap // p.pv[i])
            if ur < p.minimum[i]:
                ur = 0
            ue = min(p.ue[t][i], ecap // p.pv[i], space // p.pv[i])
            if isinstance(quota, int) and quota >= p.quota:
                ue = 0
            rd, ed = self.domains(b, t, i, ur, ue)
            if rd is not None:
                ur = max(rd)
            if ed is not None:
                ue = max(ed)
            ub[i], eu[i] = ur, ue
            r[i] = self.var(min(rd) if rd is not None else 0, ur, oldr[i])
            e[i] = self.var(min(ed) if ed is not None else 0, ue, olde[i])
            for x, domain in ((r[i], rd), (e[i], ed)):
                if domain is not None and not isinstance(x, int):
                    if len(domain) != domain[-1] - domain[0] + 1:
                        m.add_linear_expression_in_domain(
                            x, self.cp.Domain.from_values(list(domain))
                        )
            if ur:
                if p.minimum[i] > 1 and rd is None:
                    active = self.bit(oldr[i])
                    m.add(r[i] >= p.minimum[i] * active)
                    m.add(r[i] <= ur * active)
                rterms.append(p.pv[i] * r[i])
                price = p.reg[i]
                if not self.graph:
                    price += p.pack[i] * p.waste[i]
                self.cost(r[i], w * price, oldr[i])
            if ue:
                eterms.append(p.pv[i] * e[i])
                price = p.exp[i]
                if not self.graph:
                    price += p.pack[i] * p.waste[i]
                self.cost(e[i], w * price, olde[i])
        if rterms:
            m.add(sum(rterms) <= rcap)
        if ev:
            day = 1
        elif eterms:
            day = self.bit(any(olde))
            m.add(sum(e.values()) >= day)
            for i in self.items:
                if eu[i]:
                    m.add(e[i] <= eu[i] * day)
            self.cost(day, w * p.efee, int(any(olde)))
        else:
            day = 0
        if eterms:
            m.add(sum(eterms) <= ecap * day)
        outgoing_hint = quota_hint + int(any(olde))
        outgoing = quota + day
        if not isinstance(outgoing, int):
            m.add(outgoing <= p.quota)
            if t + 1 < p.T:
                qv = self.var(0, p.quota, outgoing_hint)
                m.add(qv == outgoing)
                outgoing = qv
        elif outgoing > p.quota:
            raise _InvalidPlan
        self.supplier(b, t, r, ub, rcap)
        self.orders[b] = (r, e, ub, eu)
        return space, outgoing, outgoing_hint

    def due(self, b, t, i):
        p = self.p
        lead = p.lead[i]
        anc = ((b + 1) >> lead) - 1 if lead <= t else -1
        old = p.R[anc][i] if anc >= 0 else 0
        if anc in self.orders:
            return self.orders[anc][0][i], self.orders[anc][2][i], old, anc
        return old, old, old, anc

    def finish(self):
        self.check()
        if not self.terms:
            return False
        if abs(self.cutoff) >= 1 << 61:
            raise OverflowError
        objective = self.cp.LinearExpr.sum(self.terms)
        self.m.add(objective <= self.cutoff)
        self.m.minimize(objective)
        self.check()
        return True

    def build(self):
        p, m = self.p, self.m
        root = self.root
        t0 = p.depth[root]
        initial, used = p.cache[root][:2]
        stock0 = {
            i: (sum(initial[i]), sum(initial[i]), sum(initial[i]))
            for i in self.items
        }
        stack = [(root, stock0, used, used)]
        receipts = {}

        while stack:
            self.check()
            b, inventory, quota, quota_hint = stack.pop()
            self.nodes.append(b)
            t = p.depth[b]
            w = p.weight[t]
            terminal = t + 1 == p.T
            space, outgoing, outgoing_hint = self.procurement(
                b, t, quota, quota_hint
            )
            _, e, _, eu = self.orders[b]
            receipts[b] = {}
            cold = []
            children = [{}, {}]

            for i in self.items:
                self.check()
                pk = p.pack[i]
                due, due_upper, due_old, _ = self.due(b, t, i)
                arrival = pk * (due + e[i])
                arrival_hi = pk * (due_upper + eu[i])
                arrival_old = pk * (due_old + p.E[b][i])
                receipts[b][i] = (arrival, arrival_hi, arrival_old)
                prev, prev_hi, prev_old = inventory[i]
                bound = min(p.unit_bound[i], space // p.vol[i])
                hi = min(bound, prev_hi + arrival_hi)
                full_old = prev_old + arrival_old
                full = prev + arrival
                if not isinstance(full, int):
                    x = self.var(0, hi, full_old)
                    m.add(x == full)
                    full = x
                cold.append(p.vol[i] * full)

                H = p.H[i]
                age = t - t0
                young = sum(initial[i][age + 1:])
                young_hi = young_old = young
                for back in range(min(H - 1, age + 1)):
                    d = ((b + 1) >> back) - 1
                    a, ah, ao = receipts[d][i]
                    young += a
                    young_hi += ah
                    young_old += ao

                cache = {}
                for j in (0, 1):
                    demand = p.dem[2 * b + j][i]
                    if demand in cache:
                        lost, lost_old, survivor, sh, so = cache[demand]
                    else:
                        lost_old = max(0, demand - full_old)
                        left_old = max(0, full_old - demand)
                        so = min(left_old, young_old)
                        sh = min(max(0, hi - demand), young_hi)
                        if isinstance(full, int):
                            lost = max(0, demand - full)
                            left = max(0, full - demand)
                        elif hi <= demand:
                            lost = demand - full
                            left = 0
                        elif not demand:
                            lost = 0
                            left = full
                        else:
                            lost = self.var(0, demand, lost_old)
                            m.add_max_equality(lost, [0, demand - full])
                            left = full + lost - demand
                        if not sh or H == 1:
                            survivor = 0
                        elif isinstance(left, int) and isinstance(young, int):
                            survivor = min(left, young)
                        elif (
                            age + 1 < H
                            and not any(initial[i][:age + 1])
                        ):
                            survivor = left
                        else:
                            survivor = self.var(0, sh, so)
                            m.add_min_equality(survivor, [left, young])
                        cache[demand] = (lost, lost_old, survivor, sh, so)

                    self.cost(
                        lost, (w >> 1) * (p.lost[i] + p.waste[i]), lost_old
                    )
                    self.cost(survivor, (w >> 1) * p.hold[i], so)
                    if not terminal:
                        children[j][i] = (survivor, sh, so)

            if cold:
                m.add(sum(cold) <= space)
            if not terminal:
                for j in (1, 0):
                    stack.append((
                        2 * b + 1 + j, children[j], outgoing, outgoing_hint
                    ))
        return self.finish()

    def solve(self, end):
        p, cp = self.p, self.cp
        seconds = end - time.monotonic() - max(
            0.075, 0.000008 * len(self.nodes) * p.N
        )
        if seconds < 0.035:
            return False, False
        solver = cp.CpSolver()
        params = solver.parameters
        params.num_search_workers = 2
        params.max_time_in_seconds = seconds
        params.random_seed = self.seed
        params.linearization_level = 1
        params.log_search_progress = False
        if seconds < 1.5 or self.variables > 8000 or self.graph:
            params.max_presolve_iterations = 1
        if self.graph:
            params.symmetry_level = 0
        status = solver.solve(self.m)
        if status not in (cp.OPTIMAL, cp.FEASIBLE):
            return False, False
        patch = {}
        for b in self.nodes:
            p.check()
            r, e, _, _ = self.orders[b]
            rr, ee = p.R[b].copy(), p.E[b].copy()
            changed = False
            for i in self.items:
                x = r[i] if isinstance(r[i], int) else int(solver.value(r[i]))
                y = e[i] if isinstance(e[i], int) else int(solver.value(e[i]))
                if x != rr[i] or y != ee[i]:
                    rr[i], ee[i] = x, y
                    changed = True
            if changed:
                patch[b] = (rr, ee)
        improvement = bool(patch) and p.commit_patch(self.root, patch)
        return improvement, status == cp.OPTIMAL


class _PolicyGraph(_StockFlow):
    """Joint reachable-state model with synchronized regular delivery frontiers."""

    def __init__(self, p, cp, root, items, limit, seed, width, radius,
                 rows=None, days=None):
        super().__init__(p, cp, root, items, limit, seed)
        self.graph = True
        self.width = width
        self.radius = radius
        self.rows = rows
        self.days = p.T if days is None else days
        self.rng = random.Random(seed)
        self.menus = {}
        self.arcs = 0
        self.base_day = p.depth[root]

    def menu(self, b, t, i, upper, regular):
        p = self.p
        old = p.R[b][i] if regular else p.E[b][i]
        mn = p.minimum[i] if regular else 1
        arrival = t + (p.lead[i] if regular else 0)
        if (not upper or arrival >= self.base_day + self.days
                or self.rows is not None and b not in self.rows):
            return (old,)
        if upper <= 4 + self.radius:
            return (0, *range(mn, upper + 1))
        qs = {0, old, mn, mn + 1}
        for k in range(1, self.radius + 1):
            qs.update((old - k, old + k))
        if regular:
            s = p.supplier[i]
            other = sum(p.R[b][k] for k in p.groups[s]) - old
            qs.add(p.threshold[s] - other)
            lead = p.lead[i]
            if lead <= 5:
                first = ((b + 1) << lead) - 1
                needs = []
                for d in range(first, first + (1 << lead)):
                    self.check()
                    stock = sum(p.cache[d][0][i])
                    for j in (0, 1):
                        needs.append(max(0, p.dem[2 * d + j][i] - stock))
                if needs:
                    pk = p.pack[i]
                    qs.add((max(needs) + pk - 1) // pk)
                    qs.add((sum(needs) + len(needs) * pk // 2)
                           // (len(needs) * pk))
        else:
            stock = sum(p.cache[b][0][i]) + p.due(b, t, i, p.R) * p.pack[i]
            for j in (0, 1):
                need = max(0, p.dem[2 * b + j][i] - stock)
                q = need // p.pack[i]
                qs.update((q, q + 1))
        return tuple(sorted(q for q in qs if not q or mn <= q <= upper))

    def domains(self, b, t, i, ur, ue):
        rd = self.menu(b, t, i, ur, True)
        ed = self.menu(b, t, i, ue, False)
        self.menus[b, i] = (rd, ed)
        return rd, ed

    def product(self, b, t, i, incoming, space, children):
        p, m = self.p, self.m
        old_state = p.cache[b][0][i]
        due, _, old_due, anc = self.due(b, t, i)
        old_fresh = old_due + p.E[b][i]
        rd = self.menus[anc, i][0] if (anc, i) in self.menus else (old_due,)
        ed = self.menus[b, i][1]
        options = {r + e for r in rd for e in ed}
        if len(options) > 8 + 2 * self.radius:
            nearby = sorted(options, key=lambda q: (abs(q - old_fresh), q))
            keep = set(nearby[:5 + self.radius])
            keep.update((old_fresh, min(options), max(options)))
            for j in (0, 1):
                need = max(0, p.dem[2 * b + j][i] - sum(old_state))
                target = (need + p.pack[i] - 1) // p.pack[i]
                keep.add(min(options, key=lambda q: abs(q - target)))
            options = keep
        if old_state not in incoming or old_fresh not in options:
            raise _InvalidPlan

        states = list(incoming)
        if len(states) > self.width:
            states.sort(key=lambda s: (
                s != old_state,
                abs(sum(s) - sum(old_state))
                + 0.28 * sum(abs(x - y) for x, y in zip(s, old_state))
                + self.rng.random() * 0.65
            ))
            for state in states[self.width:]:
                self.check()
                m.add(sum(incoming[state]) == 0)
            states = states[:self.width]

        volume = []
        fresh = []
        all_arcs = []
        outcome = [{}, {}]
        terminal = t + 1 == p.T
        half = p.weight[t] >> 1
        d0, d1 = p.dem[2 * b][i], p.dem[2 * b + 1][i]

        for state in states:
            self.check()
            stock = sum(state)
            valid = [
                q for q in sorted(options)
                if (stock + q * p.pack[i]) * p.vol[i] <= space
            ]
            arcs = []
            for q in valid:
                self.check()
                self.arcs += 1
                if self.arcs > 40000:
                    raise _StopSearch
                s0, c0 = _fifo(p, i, state, q, d0, terminal)
                if d0 == d1:
                    s1, c1 = s0, c0
                else:
                    s1, c1 = _fifo(p, i, state, q, d1, terminal)
                hint = state == old_state and q == old_fresh
                if len(valid) == 1 and len(incoming[state]) == 1:
                    x = incoming[state][0]
                else:
                    x = self.bit(hint)
                arcs.append(x)
                all_arcs.append(x)
                if q:
                    fresh.append(q * x)
                units = stock + p.pack[i] * q
                if units:
                    volume.append(units * p.vol[i] * x)
                self.cost(x, half * (c0 + c1), int(hint))
                if not terminal:
                    outcome[0].setdefault(s0, []).append(x)
                    outcome[1].setdefault(s1, []).append(x)
            if not arcs:
                m.add(sum(incoming[state]) == 0)
            elif not (len(valid) == 1 and len(incoming[state]) == 1):
                m.add(sum(arcs) == sum(incoming[state]))

        if not all_arcs:
            raise _InvalidPlan
        if len(all_arcs) > 1:
            m.add(sum(all_arcs) == 1)
        m.add(sum(fresh) == due + self.orders[b][1][i])
        if not terminal:
            children[0][i] = outcome[0]
            children[1][i] = outcome[1]
        return sum(volume)

    def build(self):
        p = self.p
        initial, used = p.cache[self.root][:2]
        state = {i: {initial[i]: [1]} for i in self.items}
        stack = [(self.root, state, used, used)]
        while stack:
            self.check()
            b, incoming, quota, hint = stack.pop()
            self.nodes.append(b)
            t = p.depth[b]
            space, outgoing, next_hint = self.procurement(b, t, quota, hint)
            children = [{}, {}]
            cold = []
            for i in self.items:
                self.check()
                cold.append(self.product(
                    b, t, i, incoming[i], space, children
                ))
            self.m.add(sum(cold) <= space)
            if t + 1 < p.T:
                for j in (1, 0):
                    stack.append((
                        2 * b + 1 + j, children[j], outgoing, next_hint
                    ))
        return self.finish()


class _PolicyPass:
    """Exact conditional item DP on restricted, incumbent-containing menus."""

    def __init__(self, p, i, root, limit, width):
        self.p = p
        self.i = i
        self.root = root
        self.limit = limit
        self.width = width
        self.memo = {}
        self.choice = {}
        self.info = {}
        self.inf = 10 ** 60
        self.L = min(p.T, p.lead[i])
        self.pk = p.pack[i]
        self.pv = p.pv[i]
        self.s = p.supplier[i]

    def check(self):
        self.p.check(self.limit)
        if len(self.memo) > 80000:
            raise _StopSearch

    def quantities(self, upper, mn, old, target):
        if upper < mn:
            return (0,)
        if upper <= self.width:
            return (0, *range(mn, upper + 1))
        q = {
            0, mn, mn + 1, old, old - 1, old + 1,
            target, target + 1, target - 1
        }
        if self.width >= 8:
            q.update((old - 2, old + 2, upper))
        return sorted(x for x in q if not x or mn <= x <= upper)

    def data(self, b):
        if b in self.info:
            return self.info[b]
        self.check()
        p, i = self.p, self.i
        t = p.depth[b]
        r, e = p.R[b], p.E[b]
        lots = p.cache[b][0]
        rv = ev = cold = count = 0
        for k in p.I:
            if not k & 63:
                self.check()
            if k == i:
                continue
            rv += r[k] * p.pv[k]
            ev += e[k] * p.pv[k]
            cold += (
                sum(lots[k]) * p.vol[k]
                + (e[k] + p.due(b, t, k, p.R)) * p.pv[k]
            )
            if p.supplier[k] == self.s:
                count += r[k]
        ur = min(p.ur[t][i], (p.rc[t] - rv) // self.pv)
        ue = min(p.ue[t][i], (p.ec[t] - ev) // self.pv)
        K = p.threshold[self.s]
        fee, rebate = p.fee[self.s], p.rebate[self.s]
        regs = []
        for q in self.quantities(ur, p.minimum[i], r[i], K - count):
            total = count + q
            cost = (
                q * p.reg[i] + (fee if total else 0)
                - (total * rebate if total >= K else 0)
            )
            regs.append((q, cost))
        self.info[b] = (
            p.C - cold, ue, int(ev > 0), regs,
            p.dem[2 * b][i], p.dem[2 * b + 1][i],
            p.weight[t], e[i]
        )
        return self.info[b]

    def value(self, b, lots, pipe, used):
        key = (b, lots, pipe, used)
        cached = self.memo.get(key)
        if cached is not None:
            return cached
        self.check()
        p, i = self.p, self.i
        space, ue, mandatory, regs, d0, d1, w, olde = self.data(b)
        stock = sum(lots) + pipe[0] * self.pk
        free = space - stock * p.vol[i]
        if free < 0 or used + mandatory > p.quota:
            self.memo[key] = self.inf
            return self.inf
        ue = min(ue, free // self.pv)
        if used >= p.quota:
            ue = 0
        target = (max(0, max(d0, d1) - stock) + self.pk - 1) // self.pk
        terminal = 2 * b + 1 >= p.B
        if terminal and min(p.exp[i], p.hold[i], p.waste[i]) >= 0:
            ue = min(ue, max(olde, target))

        best = self.inf
        action = None
        for e in self.quantities(ue, 1, olde, target):
            self.check()
            nex = used + int(bool(mandatory or e))
            if nex > p.quota:
                continue
            a, ca = _fifo(p, i, lots, e + pipe[0], d0, terminal)
            c, cc = _fifo(p, i, lots, e + pipe[0], d1, terminal)
            immediate = (
                (w >> 1) * (ca + cc)
                + w * (e * p.exp[i] + (p.efee if e and not mandatory else 0))
            )
            for r, price in regs:
                cost = immediate + w * price
                newpipe = pipe[1:] + (r,)
                if not terminal:
                    left = self.value(2 * b + 1, a, newpipe, nex)
                    if left >= self.inf:
                        continue
                    right = self.value(2 * b + 2, c, newpipe, nex)
                    if right >= self.inf:
                        continue
                    cost += left + right
                if cost < best:
                    best = cost
                    action = (r, e, a, c, newpipe, nex)
        self.memo[key] = best
        if action is not None:
            self.choice[key] = action
        return best

    def run(self):
        p, i, b = self.p, self.i, self.root
        lots, used = p.cache[b][:2]
        pipe = []
        for h in range(self.L):
            dist = p.lead[i] - h
            if dist <= p.depth[b]:
                pipe.append(p.R[((b + 1) >> dist) - 1][i])
            else:
                pipe.append(0)
        initial = (b, lots[i], tuple(pipe), used)
        if self.value(*initial) >= self.inf:
            return False
        stack = [initial]
        patch = {}
        while stack:
            self.check()
            state = stack.pop()
            d = state[0]
            r, e, a, c, pipe, nex = self.choice[state]
            if r != p.R[d][i] or e != p.E[d][i]:
                rr, ee = p.R[d].copy(), p.E[d].copy()
                rr[i], ee[i] = r, e
                patch[d] = (rr, ee)
            if 2 * d + 1 < p.B:
                stack.append((2 * d + 1, a, pipe, nex))
                stack.append((2 * d + 2, c, pipe, nex))
        return bool(patch) and p.commit_patch(b, patch)


class _ResponseSearch:
    """Exact incremental FIFO trajectories for synchronized multirow edits."""

    def __init__(self, p, cp, root, rows, items, limit, seed):
        self.p = p
        self.cp = cp
        self.root = root
        self.rows = tuple(sorted(rows))
        self.items = tuple(items)
        self.limit = limit
        self.seed = seed
        self.nodes = []
        self.free = {}
        self.menus = {}
        self.rng = random.Random(seed)
        self.count = 0

    def check(self):
        self.p.check(self.limit)

    def prepare(self):
        p = self.p
        stack = [self.root]
        while stack:
            self.check()
            b = stack.pop()
            self.nodes.append(b)
            lots = p.cache[b][0]
            t = p.depth[b]
            occ = 0
            for i in p.I:
                if not i & 63:
                    self.check()
                occ += (
                    sum(lots[i]) * p.vol[i]
                    + (p.E[b][i] + p.due(b, t, i, p.R)) * p.pv[i]
                )
            self.free[b] = p.C - occ
            if 2 * b + 1 < p.B:
                stack.extend((2 * b + 2, 2 * b + 1))

    def trajectory(self, i, change):
        p = self.p
        pk, v = p.pack[i], p.vol[i]
        lead = p.lead[i]
        total = 0
        volumes = {}
        affected = set()
        for (b, mode), q in change.items():
            t = p.depth[b]
            if mode:
                total += (q - p.E[b][i]) * p.exp[i] * p.weight[t]
                affected.add(b)
            else:
                total += (q - p.R[b][i]) * p.reg[i] * p.weight[t]
                if t + lead < p.T:
                    first = ((b + 1) << lead) - 1
                    for d in range(first, first + (1 << lead)):
                        if not d & 127:
                            self.check()
                        affected.add(d)
        if not affected:
            return total, volumes
        relevant = set(affected)
        for b in affected:
            while b != self.root:
                b = (b - 1) >> 1
                if b in relevant:
                    break
                relevant.add(b)
        stack = [(self.root, p.cache[self.root][0][i])]
        while stack:
            self.count += 1
            if not self.count & 63:
                self.check()
            b, lots = stack.pop()
            oldlots = p.cache[b][0][i]
            if lots == oldlots and b not in relevant:
                continue
            t = p.depth[b]
            anc = ((b + 1) >> lead) - 1 if lead <= t else -1
            olddue = p.R[anc][i] if anc >= 0 else 0
            due = change.get((anc, 0), olddue)
            olde = p.E[b][i]
            e = change.get((b, 1), olde)
            fresh = due + e
            oldfresh = olddue + olde
            if lots == oldlots and fresh == oldfresh:
                if 2 * b + 1 < p.B:
                    for j in (0, 1):
                        c = 2 * b + 1 + j
                        if c in relevant:
                            stack.append((c, p.cache[c][0][i]))
                continue
            delta = (sum(lots) - sum(oldlots) + (fresh - oldfresh) * pk) * v
            if delta:
                volumes[b] = delta
            half = p.weight[t] >> 1
            terminal = t + 1 == p.T
            for j in (0, 1):
                demand = p.dem[2 * b + j][i]
                after, cost = _fifo(p, i, lots, fresh, demand, terminal)
                _, oldcost = _fifo(p, i, oldlots, oldfresh, demand, terminal)
                total += half * (cost - oldcost)
                if not terminal:
                    c = 2 * b + j + 1
                    if c in relevant or after != p.cache[c][0][i]:
                        stack.append((c, after))
        return total, volumes

    def candidates(self, i):
        p = self.p
        base, choices = {}, {}
        for b in self.rows:
            self.check()
            t = p.depth[b]
            for mode in (0, 1):
                old = p.E[b][i] if mode else p.R[b][i]
                upper = p.ue[t][i] if mode else p.ur[t][i]
                if not upper:
                    continue
                mn = 1 if mode else p.minimum[i]
                key = (b, mode)
                base[key] = old
                if upper <= 9:
                    qs = {0, *range(mn, upper + 1)}
                else:
                    qs = {0, mn, mn + 1, old - 1, old + 1, old - 2, old + 2}
                    if mode:
                        stock = (
                            sum(p.cache[b][0][i])
                            + p.due(b, t, i, p.R) * p.pack[i]
                        )
                        for j in (0, 1):
                            need = max(0, p.dem[2 * b + j][i] - stock)
                            q = need // p.pack[i]
                            qs.update((q, q + 1))
                    else:
                        s = p.supplier[i]
                        other = sum(p.R[b][k] for k in p.groups[s]) - old
                        qs.add(p.threshold[s] - other)
                        lead = p.lead[i]
                        if lead <= 5:
                            first = ((b + 1) << lead) - 1
                            needs = []
                            for d in range(first, first + (1 << lead)):
                                for j in (0, 1):
                                    needs.append(max(
                                        0, p.dem[2 * d + j][i]
                                        - sum(p.cache[d][0][i])
                                        - p.E[d][i] * p.pack[i]
                                    ))
                            for amount in (max(needs), sum(needs) // len(needs)):
                                q = amount // p.pack[i]
                                qs.update((q, q + 1))
                choices[key] = sorted(
                    q for q in qs
                    if q != old and (not q or mn <= q <= upper)
                )

        seen = set()
        proposals = []

        def add(change):
            change = {k: q for k, q in change.items() if q != base.get(k, 0)}
            signature = tuple(sorted(change.items()))
            if signature and signature not in seen:
                seen.add(signature)
                proposals.append(change)

        for key, quantities in choices.items():
            for q in quantities:
                add({key: q})

        if len(self.rows) > 1:
            add({key: 0 for key in base})
            for mode in (0, 1):
                add({k: 0 for k in base if k[1] == mode})
            for key in base:
                b, mode = key
                if mode:
                    continue
                descendants = [
                    (d, 1) for d in self.rows
                    if (d, 1) in base
                    and p.depth[d] == p.depth[b] + p.lead[i]
                    and ((d + 1) >> p.lead[i]) - 1 == b
                ]
                if not descendants:
                    continue
                old = base[key]
                for q in choices[key]:
                    if abs(q - old) > 3 and q:
                        continue
                    change = {key: q}
                    for other in descendants:
                        target = max(0, base[other] + old - q)
                        change[other] = min(target, p.ue[p.depth[other[0]]][i])
                    add(change)

        preferred = len(proposals)
        for key, old in base.items():
            if not old:
                continue
            for other, opts in choices.items():
                if other == key:
                    continue
                current = base[other]
                close = sorted(opts, key=lambda x: abs(x - current - old))
                for q in close[:2]:
                    add({key: 0, other: q})
                mn = 1 if key[1] else p.minimum[i]
                if old - 1 >= mn and current + 1 in opts:
                    add({key: old - 1, other: current + 1})

        maximum = 90 if len(self.rows) <= 3 else 130
        if len(proposals) > maximum:
            first = proposals[:preferred]
            rest = proposals[preferred:]
            self.rng.shuffle(rest)
            if len(first) > maximum:
                first.sort(key=lambda c: min(
                    abs(q - base[k]) if q else 1 for k, q in c.items()
                ))
                first = first[:maximum]
            proposals = first + rest[:maximum - len(first)]
        return proposals

    def generate(self):
        self.prepare()
        p = self.p
        for i in self.items:
            self.check()
            opts = [({}, 0, {})]
            for change in self.candidates(i):
                self.check()
                delta, volume = self.trajectory(i, change)
                possible = True
                for b, dv in volume.items():
                    if dv <= self.free[b]:
                        continue
                    t = p.depth[b]
                    slack = self.free[b]
                    for k in self.items:
                        if k != i:
                            slack += (
                                sum(p.cache[b][0][k]) * p.vol[k]
                                + (p.E[b][k] + p.due(b, t, k, p.R))
                                * p.pv[k]
                            )
                        if slack >= dv:
                            break
                    if dv > slack:
                        possible = False
                        break
                if possible:
                    opts.append((change, delta, volume))
            if len(opts) > 1:
                self.menus[i] = opts

    def solve(self, end):
        if not self.menus:
            return False
        p, cp = self.p, self.cp
        m = cp.CpModel()
        objective = []
        cutoff = 0
        selectors, changes, space = {}, {}, {}
        for i, options in self.menus.items():
            self.check()
            xs = []
            for idx, (change, delta, volume) in enumerate(options):
                x = m.new_bool_var("")
                m.add_hint(x, int(idx == 0))
                xs.append(x)
                if delta:
                    objective.append(delta * x)
                for b, dv in volume.items():
                    space.setdefault(b, []).append(dv * x)
                for (b, mode), q in change.items():
                    old = p.E[b][i] if mode else p.R[b][i]
                    changes.setdefault((b, mode, i), []).append((q - old) * x)
            m.add_exactly_one(xs)
            selectors[i] = xs
        for b, terms in space.items():
            self.check()
            m.add(sum(terms) <= self.free[b])

        days = {}
        for b in self.rows:
            self.check()
            t = p.depth[b]
            w = p.weight[t]
            r, e = {}, {}
            for i in p.I:
                r[i] = p.R[b][i] + sum(changes.get((b, 0, i), ()))
                e[i] = p.E[b][i] + sum(changes.get((b, 1, i), ()))
            m.add(sum(p.pv[i] * r[i] for i in p.I) <= p.rc[t])
            m.add(sum(p.pv[i] * e[i] for i in p.I) <= p.ec[t])

            old_day = int(any(p.E[b]))
            if any((b, 1, i) in changes for i in self.menus):
                x = m.new_bool_var("")
                m.add_hint(x, old_day)
                m.add(sum(e.values()) >= x)
                m.add(sum(p.pv[i] * e[i] for i in p.I) <= p.ec[t] * x)
                for i in self.menus:
                    if (b, 1, i) in changes:
                        m.add(e[i] <= p.ue[t][i] * x)
                days[b] = x
                if p.efee:
                    objective.append(w * p.efee * x)
                    cutoff += w * p.efee * old_day
            else:
                days[b] = old_day

            for s in p.active_suppliers:
                self.check()
                group = p.groups[s]
                if not any((b, 0, i) in changes for i in group):
                    continue
                old = sum(p.R[b][i] for i in group)
                q = sum(r[i] for i in group)
                cap = p.rc[t] // min(p.pv[i] for i in group)
                if not cap:
                    continue
                active = m.new_bool_var("")
                m.add_hint(active, int(old > 0))
                m.add(q >= active)
                m.add(q <= cap * active)
                if p.fee[s]:
                    objective.append(w * p.fee[s] * active)
                    cutoff += w * p.fee[s] * int(old > 0)
                K = p.threshold[s]
                if p.rebate[s] and cap >= K:
                    if K == 1:
                        high = q
                    else:
                        high = m.new_int_var(0, cap, "")
                        disc = m.new_bool_var("")
                        m.add_hint(high, old if old >= K else 0)
                        m.add_hint(disc, int(old >= K))
                        m.add(disc <= active)
                        m.add(high >= K * disc)
                        m.add(high <= cap * disc)
                        m.add(q - high >= active - disc)
                        m.add(q - high <= (K - 1) * (active - disc))
                    objective.append(-w * p.rebate[s] * high)
                    if old >= K:
                        cutoff -= w * p.rebate[s] * old

        quota_rows = {}
        for b in self.nodes:
            self.check()
            if 2 * b + 1 < p.B:
                continue
            fixed = p.cache[b][1] + int(any(p.E[b]))
            d = b
            path = []
            while True:
                if d in days:
                    fixed -= int(any(p.E[d]))
                    path.append(d)
                if d == self.root:
                    break
                d = (d - 1) >> 1
            key = tuple(path)
            quota_rows[key] = max(fixed, quota_rows.get(key, 0))
        for path, fixed in quota_rows.items():
            m.add(sum(days[d] for d in path) <= p.quota - fixed)

        if not objective:
            return False
        cost = cp.LinearExpr.sum(objective)
        m.add(cost <= cutoff)
        m.minimize(cost)
        self.check()
        seconds = end - time.monotonic() - 0.045
        if seconds < 0.02:
            return False
        solver = cp.CpSolver()
        params = solver.parameters
        params.num_search_workers = 2
        params.random_seed = self.seed
        params.max_time_in_seconds = seconds
        params.max_presolve_iterations = 1
        params.linearization_level = 1
        params.symmetry_level = 0
        params.log_search_progress = False
        status = solver.solve(m)
        if status not in (cp.OPTIMAL, cp.FEASIBLE):
            return False
        patch = {}
        for i, xs in selectors.items():
            p.check()
            for idx, x in enumerate(xs):
                if solver.value(x):
                    for (b, mode), q in self.menus[i][idx][0].items():
                        if b not in patch:
                            patch[b] = (p.R[b].copy(), p.E[b].copy())
                        patch[b][mode][i] = q
                    break
        return bool(patch) and p.commit_patch(self.root, patch)


def _certified_descent(p, stop, rng):
    """Incremental exact single-entry screening with cached cold slack."""
    if not p.B or not p.N:
        return
    occupancy = [0] * p.B
    suffix_days = [0] * p.B

    def check():
        p.check(stop)

    def refresh(root):
        stack = [root]
        nodes = []
        while stack:
            check()
            b = stack.pop()
            nodes.append(b)
            t = p.depth[b]
            occupancy[b] = sum(
                sum(p.cache[b][0][i]) * p.vol[i]
                + (p.E[b][i] + p.due(b, t, i, p.R)) * p.pv[i]
                for i in p.I
            )
            if 2 * b + 1 < p.B:
                stack.extend((2 * b + 1, 2 * b + 2))
        for b in reversed(nodes):
            suffix_days[b] = int(any(p.E[b]))
            if 2 * b + 1 < p.B:
                suffix_days[b] += max(
                    suffix_days[2 * b + 1], suffix_days[2 * b + 2]
                )
        b = root
        while b:
            b = (b - 1) >> 1
            suffix_days[b] = int(any(p.E[b])) + max(
                suffix_days[2 * b + 1], suffix_days[2 * b + 2]
            )

    def fee(s, q):
        return (
            (p.fee[s] if q else 0)
            - (q * p.rebate[s] if q >= p.threshold[s] else 0)
        )

    def commit(b, patch):
        check()
        try:
            improved = p.commit_patch(b, patch)
        except _InvalidPlan:
            return False
        if improved:
            refresh(b)
        return improved

    def screen(b, i, mode):
        check()
        t = p.depth[b]
        row = p.E[b] if mode else p.R[b]
        old = row[i]
        upper = p.ue[t][i] if mode else p.ur[t][i]
        if not upper:
            return False
        if mode and not any(row) and (
            p.cache[b][1] + suffix_days[b] >= p.quota
        ):
            return False
        cap = p.ec[t] if mode else p.rc[t]
        mn = 1 if mode else p.minimum[i]
        other = sum(row[k] * p.pv[k] for k in p.I if k != i)
        upper = min(upper, (cap - other) // p.pv[i])
        if upper < mn and not old:
            return False
        if upper <= 25:
            quantities = {0, *range(mn, upper + 1)}
        else:
            quantities = {
                0, mn, mn + 1, upper, old - 2, old - 1, old + 1, old + 2
            }
            for k in range(9):
                quantities.add(mn + (upper - mn) * k // 8)
        s = p.supplier[i]
        count = sum(p.R[b][k] for k in p.groups[s] if k != i)
        if not mode:
            quantities.add(p.threshold[s] - count)
        quantities = {
            q for q in quantities
            if q != old and (q == 0 or mn <= q <= upper)
        }
        if not quantities:
            return False

        worker = _ResponseSearch(p, None, b, [b], [i], stop, 1)
        evaluated = {}

        def evaluate(q):
            if q in evaluated:
                return evaluated[q]
            check()
            delta, volumes = worker.trajectory(i, {(b, mode): q})
            if any(occupancy[d] + dv > p.C for d, dv in volumes.items()):
                evaluated[q] = None
                return None
            if mode:
                if not other:
                    delta += p.weight[t] * p.efee * (
                        int(q > 0) - int(old > 0)
                    )
            else:
                delta += p.weight[t] * (
                    fee(s, count + q) - fee(s, count + old)
                )
            evaluated[q] = delta
            return delta

        for q in quantities:
            evaluate(q)
        results = sorted(
            (v, q) for q, v in evaluated.items()
            if v is not None and v < 0
        )
        if results and upper > 25:
            _, center = results[0]
            for direction in (-1, 1):
                prev = evaluate(center)
                for k in range(1, 25):
                    q = center + k * direction
                    if q == old or not mn <= q <= upper:
                        break
                    val = evaluate(q)
                    if val is None or val >= prev:
                        break
                    prev = val
            results = sorted(
                (v, q) for q, v in evaluated.items()
                if v is not None and v < 0
            )
        for _, q in results[:3]:
            r, e = p.R[b].copy(), p.E[b].copy()
            if mode:
                e[i] = q
            else:
                r[i] = q
            if commit(b, {b: (r, e)}):
                return True
        return False

    refresh(0)
    for _ in range(25):
        check()
        queue = []
        for b in range(p.B):
            if not b & 127:
                check()
            rec = p.cache[b]
            size = (1 << (p.T - p.depth[b])) - 1
            score = (rec[5] + 0.08 * abs(rec[4]) + 1) / size ** 0.58
            queue.append((score * rng.uniform(0.8, 1.2), b))
        queue.sort(reverse=True)
        changed = False
        for _, b in queue:
            check()
            t = p.depth[b]
            if any(p.E[b]):
                changed |= commit(b, {b: (p.R[b], [0] * p.N)})
            items = list(p.I)
            rng.shuffle(items)
            for i in items:
                if p.ur[t][i]:
                    changed |= screen(b, i, 0)
                if p.ue[t][i]:
                    changed |= screen(b, i, 1)
            for s in p.active_suppliers:
                check()
                group = p.groups[s]
                if sum(p.R[b][i] > 0 for i in group) < 2:
                    continue
                r = p.R[b].copy()
                for i in group:
                    r[i] = 0
                changed |= commit(b, {b: (r, p.E[b])})
        if not changed:
            break


class _SearchController:
    """Alternate unrestricted flow, restricted state graphs and response batches."""

    def __init__(self, p, cp, stop):
        self.p = p
        self.cp = cp
        self.stop = stop
        self.rng = random.Random(971337)
        self.seed = 10937
        self.visits = {}
        self.gains = {}
        self.certified = {}
        self.proved = False
        self.graph_rate = 0.00040
        self.graph_round = 0
        self.batch_round = 0

    def left(self):
        return self.stop - time.monotonic()

    def roots(self, levels):
        depth = max(0, self.p.T - levels)
        return range((1 << depth) - 1, (1 << (depth + 1)) - 1)

    def rank(self, root, kind):
        p = self.p
        rec = p.cache[root]
        n = (1 << (p.T - p.depth[root])) - 1
        key = (root, kind)
        visits = self.visits.get(key, 0)
        return (
            (rec[5] + 0.14 * abs(rec[4]) + 1.0)
            / n ** 0.49 + 0.4 * self.gains.get(key, 0)
        ) * self.rng.uniform(0.78, 1.22) / (1 + visits) ** 1.15

    def flow(self, root, items, budget, end):
        p = self.p
        if self.cp is None or not items:
            return False, False
        items = tuple(sorted(items))
        key = (root, items)
        if self.certified.get(key) == p.best:
            return False, True
        n = (1 << (p.T - p.depth[root])) - 1
        complexity = n * sum(2 + p.H[i] for i in items)
        if complexity > 52000 or n * len(items) > 10500:
            return False, False
        now = time.monotonic()
        end = min(end, self.stop, now + budget)
        if end - now < 0.17:
            return False, False
        self.seed += 43
        try:
            model = _StockFlow(
                p, self.cp, root, items,
                now + 0.58 * (end - now), self.seed
            )
            if not model.build():
                return False, False
            improved, optimal = model.solve(end)
            if optimal:
                self.certified[key] = p.best
            return improved, optimal
        except Exception:
            return False, False

    def policy(self, end, wide=False):
        p = self.p
        queue = []
        serial = 0
        for i in p.I:
            p.check(end)
            levels = min(
                p.T, 6 if p.lead[i] <= 1 else 5 if p.lead[i] <= 2 else 4
            )
            if wide:
                levels = max(1, levels - 1)
            roots = self.roots(levels)
            if len(roots) > 80:
                roots = self.rng.sample(roots, 80)
            priority = (
                max(1, p.lost[i] * p.pack[i] - min(
                    p.reg[i] - p.rebate[p.supplier[i]], p.exp[i]
                )) + 0.30 * p.waste[i] * p.pack[i]
            ) / (p.pv[i] ** 0.42 * (1 + p.lead[i]) ** 0.35)
            for root in roots:
                p.check(end)
                rec = p.cache[root]
                score = priority * (
                    1.0 + rec[5] / max(1, abs(rec[4]))
                ) * self.rng.uniform(0.85, 1.15)
                serial += 1
                heapq.heappush(queue, (-score, serial, root, i, levels))

        while queue and time.monotonic() + 0.018 < end:
            score, _, root, i, levels = heapq.heappop(queue)
            now = time.monotonic()
            rem = end - now
            allowance = min(
                rem, max(
                    0.035,
                    min(0.42 if wide else 0.31,
                        1.8 * rem / min(24, len(queue) + 1))
                )
            )
            try:
                _PolicyPass(
                    p, i, root, now + allowance, 8 if wide else 5
                ).run()
            except _StopSearch:
                if levels > 2:
                    for c in (2 * root + 1, 2 * root + 2):
                        if c < p.B:
                            serial += 1
                            heapq.heappush(
                                queue, (score * 0.86, serial, c, i, levels - 1)
                            )
            except Exception:
                pass

    def coupled(self, root, count, style, end):
        p = self.p
        if p.N <= count:
            return tuple(p.I)
        need = [0.0] * p.N
        donor = [0.0] * p.N
        express_items = set()
        stack = [root]
        visited = 0
        while stack and visited < 31:
            p.check(end)
            b = stack.pop()
            visited += 1
            t = p.depth[b]
            weight = p.weight[t] / p.weight[p.depth[root]]
            lots = p.cache[b][0]
            stocks = []
            occupied = 0
            for i in p.I:
                if not i & 31:
                    p.check(end)
                x = sum(lots[i]) + p.pack[i] * (
                    p.E[b][i] + p.due(b, t, i, p.R)
                )
                stocks.append(x)
                occupied += x * p.vol[i]
            tight = occupied >= 0.82 * p.C
            for i in p.I:
                short = sum(
                    max(0, p.dem[2 * b + j][i] - stocks[i])
                    for j in (0, 1)
                )
                need[i] += (
                    weight * short * max(1, p.lost[i]) / p.vol[i] ** 0.4
                )
                donor[i] += weight * (
                    p.R[b][i] * p.pv[i] + 1.5 * p.E[b][i] * p.pv[i]
                    + (stocks[i] * p.vol[i] if tight else 0)
                )
                if p.E[b][i]:
                    express_items.add(i)
            if 2 * b + 1 < p.B:
                stack.extend((2 * b + 1, 2 * b + 2))
        for i in p.I:
            need[i] = (1 + need[i]) * self.rng.uniform(0.55, 1.45)
            donor[i] = (1 + donor[i]) * self.rng.uniform(0.55, 1.45)
        needy = sorted(p.I, key=lambda i: need[i], reverse=True)
        donors = sorted(p.I, key=lambda i: donor[i], reverse=True)
        selected = []
        seen = set()

        def take(i):
            if i not in seen and len(selected) < count:
                seen.add(i)
                selected.append(i)

        if style == 0:
            take(needy[0])
            for i in p.groups[p.supplier[needy[0]]]:
                take(i)
        elif style == 1 and len(express_items) <= count:
            for i in sorted(express_items, key=lambda i: -donor[i]):
                take(i)
        elif style == 2:
            take(self.rng.choice(needy[:min(5, p.N)]))
            take(donors[0])
        else:
            for i in self.rng.sample(p.I, min(count // 2, p.N)):
                take(i)
        for i, j in zip(needy, donors):
            take(i)
            take(j)
            if len(selected) >= count:
                break
        return tuple(sorted(selected))

    def cluster(self, root, kind):
        p = self.p
        rows = {root}
        t = p.depth[root]
        if kind in (1, 3) and 2 * root + 1 < p.B:
            rows.update((2 * root + 1, 2 * root + 2))
        if kind in (2, 3):
            leads = [
                p.lead[i] for i in p.I
                if p.ur[t][i] and p.lead[i] <= 3
            ]
            if leads:
                lead = self.rng.choice(leads)
                first = ((root + 1) << lead) - 1
                rows.update(range(first, first + (1 << lead)))
        if kind == 4:
            d = root
            for _ in range(4):
                if 2 * d + 1 >= p.B:
                    break
                a, b = 2 * d + 1, 2 * d + 2
                d = max(
                    (a, b),
                    key=lambda x: (
                        p.cache[x][5] + int(any(p.E[x])) * p.weight[p.depth[x]]
                    ) * self.rng.uniform(0.7, 1.3)
                )
                rows.add(d)
        return rows

    def graphs(self, end):
        p = self.p
        if self.cp is None or p.T < 2:
            return
        stale = 0
        while time.monotonic() + 0.24 < end and stale < 12:
            p.check(end)
            iteration = self.graph_round
            self.graph_round += 1
            style = iteration % 5
            target = (310, 480, 680, 360, 520)[style]
            count = min(p.N, (12, 6, 3, 8, 10)[style])
            if end - time.monotonic() < 1.0:
                target = min(target, 150)
            levels = min(
                p.T, max(2, int(math.log2(1 + target / max(1, count))))
            )
            if iteration % 7 == 5:
                levels = min(p.T, levels + 1)
            if iteration % 7 == 6:
                levels = max(2, levels - 1)
            roots = self.roots(levels)
            if len(roots) > 64:
                roots = self.rng.sample(roots, 64)
            kind = ("graph", style)
            root = max(roots, key=lambda b: self.rank(b, kind))
            group = self.coupled(root, count, style % 4, end)
            n = (1 << (p.T - p.depth[root])) - 1
            lines = n * len(group)
            key = (root, kind)
            self.visits[key] = self.visits.get(key, 0) + 1
            if lines > 2600 or n * sum(p.H[i] + 1 for i in group) > 17000:
                stale += 1
                continue
            width = 3 if lines >= 350 else 5
            if style == 3:
                width += 2
            radius = 1 if style in (0, 2) else 2
            days = p.T - p.depth[root]
            rows = None
            if style == 2 and days >= 5:
                days = min(days, max(3, min(5, p.maxlead + 2)))
            elif style == 4:
                rows = self.cluster(root, 3)
                width += 2
            now = time.monotonic()
            allowance = min(
                end - now - 0.025,
                max(0.32, min(
                    3.2, 0.24 + 0.0018 * lines + 2.3 * self.graph_rate * lines
                ))
            )
            if allowance < 0.18:
                return
            old = p.best
            self.seed += 83
            try:
                model = _PolicyGraph(
                    p, self.cp, root, group,
                    now + 0.60 * allowance, self.seed,
                    width, radius, rows, days
                )
                if model.build():
                    elapsed = time.monotonic() - now
                    self.graph_rate = (
                        0.75 * self.graph_rate + 0.25 * elapsed / max(1, lines)
                    )
                    model.solve(min(end, now + allowance))
            except Exception:
                pass
            if p.best < old:
                self.gains[key] = old - p.best
                stale = 0
            else:
                stale += 1

    def joint(self, end):
        p = self.p
        if self.cp is None:
            return
        stagnant = 0
        for round_no in range(1, 13):
            if time.monotonic() + 0.18 >= end:
                return
            p.check(end)
            candidates = []
            target = max(3, min(63, 1200 // max(1, p.N * 4)))
            levels = min(p.T, max(2, (target + 1).bit_length() - 1))
            if round_no % 3 == 0:
                levels = min(p.T, levels + 1)
            if round_no % 5 == 0:
                levels = max(1, levels - 1)
            if levels == p.T and p.T > 2:
                levels -= 1
            roots = self.roots(levels)
            if len(roots) > 160:
                roots = self.rng.sample(roots, 160)
            all_items = tuple(p.I)
            for root in roots:
                p.check(end)
                if self.certified.get((root, all_items)) == p.best:
                    continue
                candidates.append((
                    self.rank(root, -1), root, -1, all_items
                ))

            groups = [
                tuple(p.groups[s]) for s in p.active_suppliers
                if len(p.groups[s]) < p.N
            ]
            if p.N > 2:
                shuffled = list(p.I)
                self.rng.shuffle(shuffled)
                width = max(2, min(5, p.N // 3))
                groups.extend(
                    tuple(sorted(shuffled[k:k + width]))
                    for k in range(0, p.N, width)
                )
            self.rng.shuffle(groups)
            for group in groups[:8]:
                p.check(end)
                gl = min(
                    p.T, max(2, int(math.log2(
                        1 + 2400 / max(1, sum(p.H[i] + 2 for i in group))
                    )))
                )
                roots = self.roots(gl)
                if len(roots) > 24:
                    roots = self.rng.sample(roots, 24)
                kind = ("group", group)
                for root in roots:
                    if self.certified.get((root, group)) == p.best:
                        continue
                    score = self.rank(root, kind)
                    score *= (len(group) / max(1, p.N)) ** 0.4
                    candidates.append((score, root, kind, group))

            if not candidates:
                return
            candidates.sort(key=lambda x: x[0], reverse=True)
            before = p.best
            for _, root, kind, items in candidates[:6]:
                p.check(end)
                key = (root, kind)
                self.visits[key] = self.visits.get(key, 0) + 1
                n = (1 << (p.T - p.depth[root])) - 1
                lines = n * len(items)
                budget = min(2.5, 0.25 + 0.0034 * lines)
                budget *= min(1.7, 1.0 + 0.15 * self.visits[key])
                old = p.best
                improved, optimal = self.flow(root, items, budget, end)
                if improved:
                    self.gains[key] = old - p.best
                if optimal and root == 0 and len(items) == p.N:
                    self.proved = True
                    return
            stagnant = stagnant + 1 if before == p.best else 0
            if stagnant >= 3:
                return

    def batch(self, root, kind, end):
        p = self.p
        now = time.monotonic()
        if end - now < 0.055:
            return False
        rows = self.cluster(root, kind)
        n = (1 << (p.T - p.depth[root])) - 1
        width = min(p.N, max(3, min(18, 20000 // max(1, n * len(rows)))))
        items = self.coupled(root, width, kind % 4, end)
        self.seed += 101
        try:
            search = _ResponseSearch(
                p, self.cp, root, rows, items,
                now + 0.78 * (end - now), self.seed
            )
            search.generate()
            return search.solve(end)
        except Exception:
            return False

    def batches(self, end):
        p = self.p
        if self.cp is None:
            return
        stagnant = 0
        while time.monotonic() + 0.08 < end and stagnant < 5:
            p.check(end)
            self.batch_round += 1
            rounds = self.batch_round
            queue = []
            roots = (
                range(p.B) if p.B <= 1600
                else self.rng.sample(range(p.B), 1100)
            )
            for b in roots:
                if not b & 63:
                    p.check(end)
                t = p.depth[b]
                if t == p.T - 1:
                    continue
                if not any(p.ur[t]) and (
                    not p.quota or not any(p.ue[t])
                    or p.cache[b][1] >= p.quota
                ):
                    continue
                kind = (rounds + b) % 5
                if rounds == 1:
                    kind = 1 if b % 2 else 2
                score = self.rank(b, kind)
                if any(p.E[b]):
                    score *= 1.12
                queue.append((score, b, kind))
            if not queue:
                return
            queue.sort(reverse=True)
            before = p.best
            for _, b, kind in queue[:min(50, len(queue))]:
                p.check(end)
                now = time.monotonic()
                if now + 0.07 >= end:
                    return
                key = (b, kind)
                self.visits[key] = self.visits.get(key, 0) + 1
                n = (1 << (p.T - p.depth[b])) - 1
                budget = min(1.65, 0.13 + 0.0013 * n * min(p.N, 15))
                if kind in (2, 3):
                    budget *= 1.25
                old = p.best
                if self.batch(b, kind, min(end, now + budget)):
                    self.gains[key] = old - p.best
            stagnant = stagnant + 1 if before == p.best else 0

    def guarded(self, function, *args):
        try:
            function(*args)
        except Exception:
            pass

    def phase(self, function, fraction, maximum, *args):
        rem = self.left()
        if rem <= 0.14:
            return
        end = min(self.stop, time.monotonic() + min(maximum, fraction * rem))
        self.guarded(function, end, *args)

    def descend(self, seconds):
        end = min(self.stop, time.monotonic() + seconds)
        if end - time.monotonic() > 0.06:
            self.guarded(_certified_descent, self.p, end, self.rng)

    def run(self):
        p = self.p
        if self.left() < 0.15:
            return
        if self.cp is not None:
            lines = p.B * p.N
            complexity = p.B * sum(h + 2 for h in p.H)
            if lines <= 7600 and complexity <= 38000:
                fraction = (
                    0.88 if lines <= 70 else
                    0.58 if lines <= 400 else
                    0.36 if lines <= 1800 else 0.22
                )
                _, optimal = self.flow(
                    0, tuple(p.I), fraction * self.left(), self.stop
                )
                self.visits[(0, -1)] = 1
                if optimal:
                    return

        self.phase(self.policy, 0.24, 7.0, False)
        self.phase(self.policy, 0.15, 4.0, True)

        if self.cp is not None and self.left() > 0.6:
            self.phase(self.graphs, 0.17, 4.5)
            self.phase(self.joint, 0.44, 13.0)
            if self.proved:
                return

        self.descend(min(4.0, 0.21 * self.left()))

        if self.cp is not None:
            self.phase(self.batches, 0.42, 7.0)
            self.phase(self.graphs, 0.48, 7.0)

        stagnant = 0
        rounds = 0
        while self.left() > 0.30 and stagnant < 5 and rounds < 16:
            rounds += 1
            old = p.best
            if self.left() > 0.4:
                self.phase(self.policy, 0.19, 2.0, bool(rounds % 2))
            if self.cp is not None and self.left() > 0.45:
                if rounds % 3 == 1:
                    self.phase(self.graphs, 0.52, 5.0)
                elif rounds % 3 == 2:
                    self.phase(self.batches, 0.52, 4.0)
                else:
                    self.phase(self.joint, 0.48, 4.5)
                    if self.proved:
                        return
            if p.best < old and self.left() > 0.15:
                self.guarded(
                    _last_day, p,
                    min(self.stop, time.monotonic() + max(0.1, 3 * p.sim_time))
                )
            self.descend(min(2.5, 0.40 * self.left()))
            stagnant = stagnant + 1 if old == p.best else 0

        if self.cp is not None and self.left() > 0.6:
            self.phase(self.graphs, 0.75, 8.0)
        if self.left() > 0.08:
            self.descend(self.left())


def _improve(p, start):
    if not p.B or not p.N:
        return

    try:
        duration = (p.deadline - start + 1.0) / 0.8
        process_limit = _START + max(0.5 * duration, 0.9 * duration - 1.0)
        p.deadline = min(p.deadline, process_limit)
    except Exception:
        pass

    stop = p.deadline - p.reserve - 0.20
    remaining = stop - time.monotonic()
    if remaining <= 0.08:
        return

    try:
        _last_day(
            p, min(stop, time.monotonic() + min(1.6, 0.04 * remaining))
        )
    except Exception:
        pass

    remaining = stop - time.monotonic()
    if remaining <= 0.12:
        return

    complexity = p.B * (sum(p.H) + p.N)
    fraction = (
        0.045 if complexity < 2000 else
        0.11 if complexity < 25000 else 0.21
    )
    construction_end = min(
        stop, time.monotonic() + min(9.0, max(0.12, fraction * remaining))
    )
    previous = 0.0
    for variant in range(6):
        now = time.monotonic()
        if now + 1.08 * previous >= construction_end:
            break
        try:
            _ProjectedRollout(p, construction_end, variant).run()
        except _StopSearch:
            break
        except Exception:
            pass
        previous = time.monotonic() - now

    if time.monotonic() + 0.12 < stop:
        try:
            _last_day(
                p,
                min(
                    stop, time.monotonic()
                    + min(1.5, max(0.12, 4.0 * p.sim_time))
                )
            )
        except Exception:
            pass

    if time.monotonic() + 0.15 >= stop:
        return

    cp_model = None
    if time.monotonic() + 0.75 < stop:
        try:
            from ortools.sat.python import cp_model
        except Exception:
            cp_model = None

    try:
        _SearchController(p, cp_model, stop).run()
    except Exception:
        pass


# EVOLVE-BLOCK-END


def solve(instance, time_limit_s):
    start = time.monotonic(); deadline = start + 0.8 * time_limit_s - 1.0

    problem = _StockProblem(instance, deadline)
    problem.baseline()

    try:
        _improve(problem, start)
    except Exception:
        pass

    return problem.result()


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
