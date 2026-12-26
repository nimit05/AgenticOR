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

class _ConstructiveSearch:
    def __init__(self, problem, limit, variant):
        self.p = problem
        self.limit = limit
        self.variant = variant
        self.rng = random.Random(31871 + 101 * variant)
        self.carry = (0.48, 0.78, 0.27, 0.62, 0.90)[variant % 5]
        self.opportunity = (0.18, 0.35, 0.05, 0.23, 0.48)[variant % 5]
        self.density = (0.78, 0.98, 0.55, 0.86, 0.70)[variant % 5]

    def check(self):
        self.p.check(self.limit)

    def projection(self, b, t, lots, R, express, horizon):
        p = self.p
        states = [(b, lots)]
        levels = []
        slack = []

        for h in range(horizon + 1):
            self.check()
            nxt = []
            level = []
            free = p.C

            for node, inventory in states:
                self.check()
                arrivals = p.receipts(node, t + h, R)
                if h == 0:
                    arrivals = tuple(
                        x + y for x, y in zip(arrivals, express)
                    )

                stocks = tuple(
                    sum(row) + q * k
                    for row, q, k in zip(inventory, arrivals, p.pack)
                )
                space = p.C - sum(
                    x * v for x, v in zip(stocks, p.vol)
                )
                free = min(free, space)
                level.append((node, stocks))

                if h < horizon:
                    for j in (0, 1):
                        self.check()
                        edge = 2 * node + j
                        child_lots = p.advance(
                            inventory, arrivals, p.dem[edge]
                        )[0]
                        nxt.append((edge + 1, child_lots))

            levels.append(level)
            slack.append(free)
            states = nxt

        return levels, slack

    def quantity_options(self, upper, minimum, target, threshold=0):
        self.check()
        if upper < minimum:
            return ()
        if upper - minimum <= 10:
            return range(minimum, upper + 1)

        candidates = {
            minimum, minimum + 1, minimum + 2, upper,
            target - 1, target, target + 1, target + 2,
            threshold, threshold - 1, threshold + 1,
            (target + minimum) // 2,
        }
        return sorted(q for q in candidates if minimum <= q <= upper)

    def profits(self, i, level, day, upper, minimum, price, threshold=0):
        p = self.p
        if upper < minimum:
            return []

        needs = []
        future = []
        useful = 0
        carry_possible = p.H[i] > 1 and day + 1 < p.T

        for node, stock in level:
            self.check()
            on_hand = stock[i]
            for j in (0, 1):
                self.check()
                edge = 2 * node + j
                d = p.dem[edge][i]
                need = max(0, d - on_hand)
                needs.append(need)

                if carry_possible:
                    child = edge + 1
                    remaining = max(0, on_hand - d)
                    d1 = p.dem[2 * child][i]
                    d2 = p.dem[2 * child + 1][i]
                    f = (
                        max(0, d1 - remaining)
                        + max(0, d2 - remaining)
                    ) * 0.5
                    future.append(f)
                    useful = max(useful, need + f * self.carry)
                else:
                    future.append(0)
                    useful = max(useful, need)

        pack = p.pack[i]
        target = int(math.ceil(useful / pack))
        opts = self.quantity_options(upper, minimum, target, threshold)
        result = []
        loss = p.lost[i]
        spoil = p.waste[i]
        holding = p.hold[i] if p.H[i] > 1 else 0
        count = len(needs)

        for q in opts:
            self.check()
            units = q * pack
            gain = 0.0

            for need, f in zip(needs, future):
                self.check()
                sold = min(need, units)
                left = units - sold
                gain += loss * sold - holding * left

                if carry_possible:
                    carried_sale = min(left, f)
                    gain += self.carry * loss * carried_sale
                    gain -= spoil * max(
                        0.0, left - self.carry * carried_sale
                    )
                else:
                    gain -= spoil * left

            result.append((q, gain / count - q * price))

        return result

    def choose_express(self, b, t, used, levels, slack):
        p = self.p
        e = [0] * p.N
        if used >= p.quota or not p.ec[t]:
            return e

        options = []

        for i in p.I:
            self.check()
            h = min(len(slack), p.H[i])
            free = min(slack[:h])
            upper = min(p.ue[t][i], free // p.pv[i])
            if upper <= 0:
                continue

            choices = self.profits(
                i, levels[0], t, upper, 1, p.exp[i]
            )
            for q, gain in choices:
                self.check()
                if gain > 0:
                    density = gain / ((q * p.pv[i]) ** self.density)
                    if self.variant >= 3:
                        density *= self.rng.uniform(0.90, 1.10)
                    options.append((density, gain, i, q))

        options.sort(reverse=True)
        residual = slack.copy()
        cap = p.ec[t]
        total = 0.0

        for _, gain, i, q in options:
            self.check()
            if e[i]:
                continue

            volume = q * p.pv[i]
            end = min(len(residual), p.H[i])
            if volume > cap or volume > min(residual[:end]):
                continue

            e[i] = q
            cap -= volume
            total += gain

            for h in range(end):
                self.check()
                residual[h] -= volume

        if not total:
            return [0] * p.N

        if cap:
            for i in p.I:
                self.check()
                if not e[i]:
                    continue

                end = min(len(residual), p.H[i])
                extra = min(cap, min(residual[:end])) // p.pv[i]
                if extra <= 0:
                    continue

                opts = self.profits(
                    i, levels[0], t, e[i] + extra, e[i], p.exp[i]
                )
                if not opts:
                    continue

                old_gain = opts[0][1]
                best_q, best_gain = max(opts, key=lambda x: x[1])
                if best_gain > old_gain:
                    vol = (best_q - e[i]) * p.pv[i]
                    cap -= vol
                    e[i] = best_q
                    total += best_gain - old_gain
                    for h in range(end):
                        self.check()
                        residual[h] -= vol

        remaining_days = p.T - t
        remaining_quota = p.quota - used
        opportunity = 0.0

        if remaining_days > remaining_quota:
            scarcity = 1.0 - remaining_quota / remaining_days
            opportunity = self.opportunity * scarcity * sum(
                max(0, p.lost[i] * p.pack[i] - p.exp[i])
                for i in p.I
            )

        if total <= p.efee + opportunity:
            return [0] * p.N

        return e

    def choose_regular(self, t, levels, slack):
        p = self.p
        r = [0] * p.N
        if not p.rc[t]:
            return r

        options = {}

        for i in p.I:
            self.check()
            if not p.ur[t][i]:
                continue

            lead = p.lead[i]
            if lead >= len(levels):
                continue

            end = min(len(slack), lead + p.H[i])
            free = min(slack[lead:end])
            upper = min(p.ur[t][i], free // p.pv[i])
            if upper < p.minimum[i]:
                continue

            s = p.supplier[i]
            choices = self.profits(
                i, levels[lead], t + lead, upper,
                p.minimum[i], p.reg[i], p.threshold[s]
            )
            if choices:
                options[i] = choices

        if not options:
            return r

        capacity = p.rc[t]
        residual = slack.copy()
        remaining = set(p.active_suppliers)

        while remaining and capacity:
            self.check()
            best = None

            for s in remaining:
                self.check()
                items = [i for i in p.groups[s] if i in options]
                if not items:
                    continue
                K = p.threshold[s]
                rebate = p.rebate[s]

                for discounted in (False, True):
                    self.check()
                    if discounted and not rebate:
                        continue

                    lines = []
                    for i in items:
                        self.check()
                        for q, gain in options[i]:
                            self.check()
                            value = gain + (
                                q * rebate if discounted else 0
                            )
                            vol = q * p.pv[i]
                            if value > 0 or discounted:
                                priority = value / (vol ** self.density)
                                lines.append(
                                    (priority, value, i, q, gain)
                                )

                    lines.sort(reverse=True)
                    chosen = {}
                    usedvol = 0
                    gain_sum = 0.0
                    count = 0
                    available = residual.copy()

                    for _, value, i, q, gain in lines:
                        self.check()
                        if i in chosen:
                            continue
                        if value <= 0 and (not discounted or count >= K):
                            break

                        vol = q * p.pv[i]
                        lead = p.lead[i]
                        end = min(len(available), lead + p.H[i])

                        if (usedvol + vol > capacity
                                or vol > min(available[lead:end])):
                            continue

                        chosen[i] = (q, gain)
                        usedvol += vol
                        count += q
                        gain_sum += gain

                        for h in range(lead, end):
                            self.check()
                            available[h] -= vol

                    for i in list(chosen):
                        self.check()
                        oldq, oldgain = chosen[i]
                        lead = p.lead[i]
                        end = min(len(available), lead + p.H[i])
                        max_extra = min(
                            capacity - usedvol, min(available[lead:end])
                        ) // p.pv[i]

                        if max_extra <= 0:
                            continue

                        upgrade = None

                        for q, gain in options[i]:
                            self.check()
                            if q <= oldq or q - oldq > max_extra:
                                continue

                            diff = gain - oldgain
                            new_count = count + q - oldq

                            if discounted:
                                diff += rebate * (q - oldq)
                                if count < K <= new_count:
                                    diff += rebate * count

                            if diff > 0 and (
                                upgrade is None or diff > upgrade[0]
                            ):
                                upgrade = (diff, q, gain)

                        if upgrade is not None:
                            _, q, gain = upgrade
                            dv = (q - oldq) * p.pv[i]
                            usedvol += dv
                            count += q - oldq
                            gain_sum += gain - oldgain
                            chosen[i] = (q, gain)

                            for h in range(lead, end):
                                self.check()
                                available[h] -= dv

                    if not count or (discounted and count < K):
                        continue

                    net = gain_sum - p.fee[s]
                    if count >= K:
                        net += count * rebate
                    if net <= 0:
                        continue

                    score = net / (usedvol ** self.density)
                    if self.variant >= 3:
                        score *= self.rng.uniform(0.92, 1.08)

                    if best is None or score > best[0]:
                        best = (score, s, chosen, available, usedvol)

            if best is None:
                break

            _, s, chosen, residual, usedvol = best
            for i, (q, _) in chosen.items():
                self.check()
                r[i] = q

            capacity -= usedvol
            remaining.remove(s)

        return r

    def build_node(self, b, t, lots, used, R, E):
        p = self.p
        self.check()

        regular_possible = any(p.ur[t])
        express_possible = used < p.quota and any(p.ue[t])

        if not regular_possible and not express_possible:
            return

        horizon = min(p.T - t - 1, p.maxlead)

        # Restrict exponential projection work for unusually long leads.
        if horizon > 5:
            return

        levels, slack = self.projection(
            b, t, lots, R, p.zeros, horizon
        )

        if express_possible:
            e = self.choose_express(b, t, used, levels, slack)
            E[b] = e

            if any(e) and regular_possible:
                levels, slack = self.projection(
                    b, t, lots, R, e, horizon
                )

        if regular_possible:
            R[b] = self.choose_regular(t, levels, slack)

    def run(self):
        p = self.p
        R = [[0] * p.N for _ in range(p.B)]
        E = [[0] * p.N for _ in range(p.B)]
        value, records = p.replay(
            R, E, collect=True, builder=self.build_node, limit=self.limit
        )
        p.commit_full(R, E, value, records)


def _terminal_pass(p, limit):
    """Optimize independent final-day express orders by sparse knapsack."""
    if not p.quota:
        return

    last = (1 << (p.T - 1)) - 1
    R = p.R.copy()
    E = p.E.copy()
    changed = False

    for b in range(last, p.B):
        p.check(limit)
        lots, used = p.cache[b][:2]
        if used >= p.quota:
            continue

        t = p.T - 1
        due = p.receipts(b, t, R)
        stock = [
            sum(lots[i]) + due[i] * p.pack[i] for i in p.I
        ]
        occupied = sum(q * v for q, v in zip(stock, p.vol))
        cap = min(p.ec[t], p.C - occupied)

        if cap <= 0:
            continue

        frontier = {0: (0, ())}

        for i in p.I:
            p.check(limit)
            upper = min(cap // p.pv[i], p.ue[t][i])
            needs = [
                max(0, p.dem[2 * b + j][i] - stock[i])
                for j in (0, 1)
            ]

            if p.exp[i] >= 0 and p.waste[i] >= 0 and p.hold[i] >= 0:
                upper = min(
                    upper, (max(needs) + p.pack[i] - 1) // p.pack[i]
                )

            opts = [(0, 0, 0)]

            if upper <= 64:
                quantities = range(1, upper + 1)
            else:
                quantities = sorted({
                    q for n in needs
                    for q in (
                        1, n // p.pack[i], n // p.pack[i] + 1, upper
                    )
                    if 0 < q <= upper
                })

            for q in quantities:
                p.check(limit)
                units = q * p.pack[i]
                sold = min(units, needs[0]) + min(units, needs[1])
                left = 2 * units - sold
                gain = (
                    sold * p.lost[i] - 2 * q * p.exp[i]
                    - left * (
                        p.waste[i] + (p.hold[i] if p.H[i] > 1 else 0)
                    )
                )
                if gain > 0:
                    opts.append((q * p.pv[i], gain, q))

            nxt = {}

            for vol, (gain, choices) in frontier.items():
                p.check(limit)
                for dv, dg, q in opts:
                    p.check(limit)
                    newvol = vol + dv
                    if newvol <= cap:
                        val = gain + dg
                        if newvol not in nxt or val > nxt[newvol][0]:
                            nxt[newvol] = (val, choices + (q,))

            frontier = {}
            record = -1

            for vol in sorted(nxt):
                p.check(limit)
                if nxt[vol][0] > record:
                    record = nxt[vol][0]
                    frontier[vol] = nxt[vol]

            if len(frontier) > 500:
                keys = sorted(frontier)
                step = (len(keys) + 399) // 400
                chosen = keys[::step] + [keys[-1]]
                frontier = {v: frontier[v] for v in chosen}

        gain, choices = max(frontier.values(), key=lambda x: x[0])
        row = (
            list(choices) if gain > 2 * p.efee else [0] * p.N
        )

        if row != E[b]:
            E[b] = row
            changed = True

    if changed:
        value, records = p.replay(R, E, collect=True, limit=limit)
        p.commit_full(R, E, value, records)


# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START

class _ExtensiveModel:
    """
    Exact cumulative-prefix FEFO model for a complete descendant subtree.

    Stock expressions are represented as:
        (expression, lower_bound, upper_bound, incumbent_value).
    """

    def __init__(self, p, cp, root, free_items, build_limit, seed):
        self.p = p
        self.cp = cp
        self.root = root
        self.free = tuple(sorted(free_items))
        self.free_set = set(self.free)
        self.fixed = tuple(i for i in p.I if i not in self.free_set)
        self.limit = build_limit
        self.seed = seed
        self.model = cp.CpModel()
        self.orders = {}
        self.obj = []
        self.obj_hint = 0
        self.num_max = 0
        self.nodes = []
        self.var_count = 0
        self.zero = (0, 0, 0, 0)
        self.groups = {}

        for i in self.free:
            self.check()
            self.groups.setdefault(p.supplier[i], []).append(i)

    def check(self):
        self.p.check(self.limit)

    def integer(self, lb, ub, hint):
        if not (lb <= hint <= ub):
            raise _InvalidPlan
        if lb == ub:
            return int(lb)
        if max(abs(lb), abs(ub)) >= (1 << 60):
            raise OverflowError

        x = self.model.new_int_var(int(lb), int(ub), "")
        self.model.add_hint(x, int(hint))
        self.var_count += 1
        return x

    def boolean(self, hint):
        x = self.model.new_bool_var("")
        self.model.add_hint(x, int(bool(hint)))
        self.var_count += 1
        return x

    def term(self, coefficient, expression, hint):
        if coefficient and not isinstance(expression, int):
            self.obj.append((int(coefficient), expression))
            self.obj_hint += int(coefficient) * int(hint)

    def positive(self, prefix, demand, epigraph=False):
        x, lo, hi, hint = prefix

        if hi <= demand:
            return self.zero
        if demand == 0:
            return prefix

        if lo >= demand:
            return (
                x - demand, lo - demand, hi - demand, hint - demand
            )

        value = max(0, hint - demand)
        y = self.integer(0, hi - demand, value)
        if epigraph:
            self.model.add(y >= x - demand)
        else:
            self.model.add_max_equality(y, [0, x - demand])
            self.num_max += 1
        return (y, 0, hi - demand, value)

    def difference(self, a, b, bound):
        if a is b:
            return self.zero
        if b[2] == 0:
            return a

        hi = min(bound, a[2] - b[1])
        lo = max(0, a[1] - b[2])
        hint = a[3] - b[3]

        if hi <= 0:
            return self.zero
        if hi == lo:
            return (lo, lo, lo, lo)

        return (a[0] - b[0], lo, hi, hint)

    def make_orders(self, b, t, incoming_used):
        p = self.p
        m = self.model
        oldr, olde = p.R[b], p.E[b]

        fixed_rv = sum(oldr[i] * p.pv[i] for i in self.fixed)
        fixed_ev = sum(olde[i] * p.pv[i] for i in self.fixed)
        fixed_express = any(olde[i] for i in self.fixed)

        rcap = p.rc[t] - fixed_rv
        ecap = p.ec[t] - fixed_ev
        w = p.weight[t]

        if rcap < 0 or ecap < 0:
            raise _InvalidPlan

        regular = {}
        express = {}
        rbounds = {}
        ebounds = {}
        rvol = []
        evol = []

        x = None
        if fixed_express:
            x = 1
        elif incoming_used[1] >= p.quota:
            x = 0

        for i in self.free:
            self.check()
            ur = min(p.ur[t][i], rcap // p.pv[i])
            if ur < p.minimum[i]:
                ur = 0

            ue = min(p.ue[t][i], ecap // p.pv[i])
            if isinstance(x, int) and x == 0:
                ue = 0

            r = self.integer(0, ur, oldr[i]) if ur else 0
            e = self.integer(0, ue, olde[i]) if ue else 0

            regular[i] = r
            express[i] = e
            rbounds[i] = ur
            ebounds[i] = ue

            if ur:
                if p.minimum[i] > 1:
                    y = self.boolean(oldr[i] > 0)
                    m.add(r >= p.minimum[i] * y)
                    m.add(r <= ur * y)

                rvol.append(p.pv[i] * r)
                self.term(w * p.reg[i], r, oldr[i])

            if ue:
                if x is None:
                    x = self.boolean(any(olde))
                if not isinstance(x, int):
                    m.add(e <= ue * x)

                evol.append(p.pv[i] * e)
                self.term(w * p.exp[i], e, olde[i])

        if x is None:
            x = 0

        if rvol:
            m.add(sum(rvol) <= rcap)

        if evol:
            m.add(sum(evol) <= ecap)
            if not isinstance(x, int):
                m.add(sum(express.values()) >= x)
                m.add(sum(evol) <= ecap * x)

        self.term(w * p.efee, x, int(any(olde)))

        for s, group in self.groups.items():
            self.check()
            allowed = [i for i in group if rbounds[i]]
            if not allowed:
                continue

            fixed_count = sum(
                oldr[i] for i in p.groups[s] if i not in self.free_set
            )
            oldcount = sum(oldr[i] for i in p.groups[s])
            maximum = fixed_count + min(
                sum(rbounds[i] for i in allowed),
                rcap // min(p.pv[i] for i in allowed)
            )
            Q = fixed_count + sum(regular[i] for i in allowed)
            K = p.threshold[s]

            if fixed_count:
                z = 1
            else:
                z = self.boolean(oldcount > 0)
                m.add(Q >= z)
                m.add(Q <= maximum * z)

                for i in allowed:
                    self.check()
                    m.add(regular[i] <= rbounds[i] * z)

            self.term(w * p.fee[s], z, int(oldcount > 0))

            if p.rebate[s] and maximum >= K:
                if K <= 1 or fixed_count >= K:
                    self.term(-w * p.rebate[s], Q, oldcount)
                else:
                    g = self.boolean(oldcount >= K)

                    if not isinstance(z, int):
                        m.add(g <= z)

                    low = self.integer(
                        0, K - 1, oldcount if oldcount < K else 0
                    )
                    high = self.integer(
                        0, maximum, oldcount if oldcount >= K else 0
                    )

                    m.add(Q == low + high)
                    m.add(low >= z - g)
                    m.add(low <= (K - 1) * (z - g))
                    m.add(high >= K * g)
                    m.add(high <= maximum * g)

                    m.add(Q >= K * g)
                    m.add(
                        Q <= (K - 1) * z + (maximum - K + 1) * g
                    )

                    self.term(
                        -w * p.rebate[s], high,
                        oldcount if oldcount >= K else 0
                    )

        uexpr, ulo, uhi, uhint = incoming_used
        xhint = int(any(olde))
        new_hint = uhint + xhint

        if isinstance(x, int):
            newlo = ulo + x
            newhi = min(p.quota, uhi + x)
            expr = uexpr + x
            if uhi + x > p.quota:
                m.add(expr <= p.quota)
        else:
            newlo = ulo
            newhi = min(p.quota, uhi + 1)
            expr = uexpr + x
            m.add(expr <= p.quota)

        if newlo > newhi or new_hint > p.quota:
            raise _InvalidPlan

        if newlo == newhi:
            if not isinstance(expr, int):
                m.add(expr == newlo)
            used = (newlo, newlo, newlo, new_hint)
        elif t + 1 < p.T and not isinstance(x, int):
            uv = self.integer(newlo, newhi, new_hint)
            m.add(uv == expr)
            used = (uv, newlo, newhi, new_hint)
        else:
            used = (expr, newlo, newhi, new_hint)

        self.orders[b] = (regular, express, rbounds, ebounds)
        return regular, express, rbounds, ebounds, used

    def build(self):
        p = self.p
        m = self.model
        root = self.root
        initial, used0 = p.cache[root][:2]
        state = {}

        for i in self.free:
            self.check()
            state[i] = tuple(
                (q, q, q, q) for q in accumulate(initial[i])
            )

        stack = [(root, state, (used0, used0, used0, used0))]

        while stack:
            self.check()
            b, incoming, used = stack.pop()
            self.nodes.append(b)

            t = p.depth[b]
            terminal = t + 1 == p.T
            w2 = p.weight[t] >> 1

            regular, express, rbounds, ebounds, outgoing_used = (
                self.make_orders(b, t, used)
            )

            fixed_space = 0
            if self.fixed:
                lots = p.cache[b][0]
                for i in self.fixed:
                    self.check()
                    delivered = p.E[b][i] + p.due(b, t, i, p.R)
                    fixed_space += p.vol[i] * (
                        sum(lots[i]) + delivered * p.pack[i]
                    )

            space = p.C - fixed_space
            if space < 0:
                raise _InvalidPlan

            cold_terms = []
            child_state = [{}, {}]

            for i in self.free:
                self.check()

                lead = p.lead[i]
                ancestor = (
                    ((b + 1) >> lead) - 1 if lead <= t else -1
                )

                if ancestor in self.orders:
                    due = self.orders[ancestor][0][i]
                    due_hi = self.orders[ancestor][2][i]
                    due_lo = 0
                    due_hint = p.R[ancestor][i]
                elif ancestor >= 0:
                    due = due_hi = due_lo = due_hint = p.R[ancestor][i]
                else:
                    due = due_hi = due_lo = due_hint = 0

                pk = p.pack[i]
                unit_cap = min(p.unit_bound[i], space // p.vol[i])
                previous = incoming[i]
                last = previous[-1]

                lo = last[1] + pk * due_lo
                hi = min(
                    unit_cap, last[2] + pk * (due_hi + ebounds[i])
                )
                hint = last[3] + pk * (due_hint + p.E[b][i])
                expr = last[0] + pk * (due + express[i])

                if hi < lo or not (lo <= hint <= hi):
                    raise _InvalidPlan

                if hi == lo:
                    if not isinstance(expr, int):
                        m.add(expr == lo)
                    full = (lo, lo, lo, lo)
                else:
                    full = (expr, lo, hi, hint)

                cold_terms.append(p.vol[i] * full[0])
                prefixes = previous[:-1] + (full,)
                outcome_cache = {}

                for j in (0, 1):
                    self.check()
                    demand = p.dem[2 * b + j][i]

                    if demand in outcome_cache:
                        unsold, following = outcome_cache[demand]
                    else:
                        if terminal:
                            if len(prefixes) == 1:
                                first = lastw = self.positive(
                                    full, demand,
                                    epigraph=p.lost[i] + p.waste[i] >= 0
                                )
                            else:
                                first = self.positive(prefixes[0], demand)
                                lastw = self.positive(
                                    full, demand,
                                    epigraph=(
                                        p.lost[i] + p.hold[i]
                                        + p.waste[i] >= 0
                                    )
                                )
                            unsold = (first, lastw)
                            following = None
                        else:
                            ws = []
                            for prefix in prefixes:
                                self.check()
                                ws.append(self.positive(prefix, demand))

                            unsold = (ws[0], ws[-1])

                            if len(ws) == 1:
                                following = (self.zero,)
                            else:
                                aged = []

                                for k in range(1, len(ws)):
                                    self.check()
                                    a = self.difference(
                                        ws[k], ws[0], unit_cap
                                    )

                                    if (
                                        not isinstance(a[0], int)
                                        and ws[0][2] > 0
                                        and a[2] > a[1]
                                    ):
                                        y = self.integer(
                                            a[1], a[2], a[3]
                                        )
                                        m.add(y == a[0])
                                        a = (y, a[1], a[2], a[3])

                                    aged.append(a)

                                following = tuple(aged) + (aged[-1],)

                        outcome_cache[demand] = (unsold, following)

                    first, lastw = unsold

                    # Lost = demand - full + lastw.
                    # Survivors = lastw - first.
                    # Final disposal applies after the holding charge.
                    hold_cost = p.hold[i] + (
                        p.waste[i] if terminal else 0
                    )

                    self.term(
                        -w2 * p.lost[i], full[0], full[3]
                    )
                    self.term(
                        w2 * (p.lost[i] + hold_cost),
                        lastw[0], lastw[3]
                    )
                    self.term(
                        w2 * (p.waste[i] - hold_cost),
                        first[0], first[3]
                    )

                    if not terminal:
                        child_state[j][i] = following

            if cold_terms:
                total_space = sum(cold_terms)
                if isinstance(total_space, int):
                    if total_space > space:
                        raise _InvalidPlan
                else:
                    m.add(total_space <= space)

            if not terminal:
                stack.append(
                    (2 * b + 2, child_state[1], outgoing_used)
                )
                stack.append(
                    (2 * b + 1, child_state[0], outgoing_used)
                )

        self.check()

        if not self.obj:
            return False

        divisor = 0
        for coeff, _ in self.obj:
            self.check()
            divisor = math.gcd(divisor, abs(coeff))
            if divisor == 1:
                break

        divisor = max(1, divisor)
        terms = []

        for coeff, x in self.obj:
            self.check()
            terms.append((coeff // divisor) * x)

        objective = self.cp.LinearExpr.sum(terms)
        cutoff = self.obj_hint // divisor

        if abs(cutoff) >= (1 << 61):
            raise OverflowError

        m.add(objective <= cutoff)
        m.minimize(objective)
        self.check()

        if m.validate():
            raise OverflowError

        self.check()
        return True

    def solve(self, seconds, outer_deadline):
        p = self.p
        cp = self.cp
        left = outer_deadline - time.monotonic()

        seconds = min(
            seconds,
            left - max(0.15, 0.000007 * len(self.nodes) * p.N)
        )

        if seconds < 0.04:
            return False, False

        solver = cp.CpSolver()
        params = solver.parameters
        params.max_time_in_seconds = float(seconds)
        params.num_search_workers = 2
        params.random_seed = self.seed
        params.log_search_progress = False
        params.cp_model_presolve = True
        params.linearization_level = 1

        if self.var_count > 12000:
            params.max_presolve_iterations = 2
        if seconds < 1.0:
            params.max_presolve_iterations = 1

        status = solver.solve(self.model)

        if status not in (cp.OPTIMAL, cp.FEASIBLE):
            return False, False

        patch = {}

        for b in self.nodes:
            p.check()
            regular, express, _, _ = self.orders[b]
            r = p.R[b].copy()
            e = p.E[b].copy()

            for i in self.free:
                p.check()
                rx = regular[i]
                ex = express[i]
                r[i] = (
                    rx if isinstance(rx, int) else int(solver.value(rx))
                )
                e[i] = (
                    ex if isinstance(ex, int) else int(solver.value(ex))
                )

            patch[b] = (r, e)

        improved = p.commit_patch(self.root, patch)
        return improved, status == cp.OPTIMAL


class _ItemPolicyDP:
    """Optimize one product throughout a subtree, fixing all other orders."""

    def __init__(self, p, item, root, limit, width):
        self.p = p
        self.i = item
        self.root = root
        self.limit = limit
        self.width = width
        self.memo = {}
        self.actions = {}
        self.info = {}
        self.steps = 0

        i = item
        self.pk = p.pack[i]
        self.pv = p.pv[i]
        self.vol = p.vol[i]
        self.H = p.H[i]
        self.L = min(p.T, p.lead[i])
        self.minimum = p.minimum[i]
        self.s = p.supplier[i]
        self.inf = 10 ** 50
        self.max_states = 95000

    def check(self):
        self.p.check(self.limit)
        if len(self.memo) >= self.max_states:
            raise _StopSearch

    def node_data(self, b):
        if b in self.info:
            return self.info[b]

        self.check()
        p, i = self.p, self.i
        t = p.depth[b]
        r, e = p.R[b], p.E[b]
        lots = p.cache[b][0]

        rv = ev = occupied = other_count = 0
        for k in p.I:
            if not (k & 31):
                self.check()
            if k == i:
                continue
            rv += r[k] * p.pv[k]
            ev += e[k] * p.pv[k]
            occupied += (
                sum(lots[k]) * p.vol[k]
                + (e[k] + p.due(b, t, k, p.R)) * p.pv[k]
            )
            if p.supplier[k] == self.s:
                other_count += r[k]

        ru = min(p.ur[t][i], (p.rc[t] - rv) // self.pv)
        eu = min(p.ue[t][i], (p.ec[t] - ev) // self.pv)
        space = p.C - occupied
        mandatory = int(ev > 0)

        threshold = p.threshold[self.s]
        rebate = p.rebate[self.s]
        fee = p.fee[self.s]
        base = (
            (fee if other_count else 0)
            - (other_count * rebate if other_count >= threshold else 0)
        )

        target = max(0, threshold - other_count)
        regular = []

        for q in self.options(ru, self.minimum, r[i], target):
            self.check()
            count = other_count + q
            extra = (
                q * p.reg[i]
                + (fee if count else 0)
                - (count * rebate if count >= threshold else 0)
                - base
            )
            regular.append((q, extra))

        demand = (p.dem[2 * b][i], p.dem[2 * b + 1][i])
        data = (
            t, space, eu, mandatory, regular, demand, e[i],
            p.weight[t]
        )
        self.info[b] = data
        return data

    def options(self, upper, minimum, old, target):
        if upper < minimum:
            return (0,)

        if upper <= self.width:
            return (0, *range(minimum, upper + 1))

        # Retain the incumbent plus economically important breakpoints.
        values = {
            0, minimum, minimum + 1, old,
            old - 1, old + 1, target, target - 1, target + 1
        }
        if self.width >= 7:
            values.update((old - 2, old + 2, upper))

        return sorted(
            q for q in values
            if q == 0 or minimum <= q <= upper
        )

    def transition(self, lots, arrival, d, terminal):
        p, i = self.p, self.i
        row = list(lots)
        row[-1] += arrival * self.pk

        for k in range(self.H):
            if not d:
                break
            if not (k & 31):
                self.check()
            sold = min(d, row[k])
            row[k] -= sold
            d -= sold

        remaining = sum(row) - row[0]
        cost = (
            p.lost[i] * d
            + p.hold[i] * remaining
            + p.waste[i] * (
                row[0] + (remaining if terminal else 0)
            )
        )
        return tuple(row[1:]) + (0,), cost

    def value(self, b, lots, pipe, used):
        key = (b, lots, pipe, used)
        cached = self.memo.get(key)
        if cached is not None:
            return cached

        self.check()
        p, i = self.p, self.i
        t, space, eu, mandatory, regs, demands, olde, w = (
            self.node_data(b)
        )

        due = pipe[0]
        stock = sum(lots) + due * self.pk
        free = space - stock * self.vol
        if free < 0 or used + mandatory > p.quota:
            self.memo[key] = self.inf
            return self.inf

        eu = min(eu, free // self.pv)
        if used >= p.quota:
            eu = 0

        terminal = t + 1 == p.T
        need = max(0, max(demands) - stock)
        target = (need + self.pk - 1) // self.pk

        if terminal and min(p.exp[i], p.waste[i], p.hold[i]) >= 0:
            eu = min(eu, max(target, olde))

        best = self.inf
        chosen = None

        for e in self.options(eu, 1, olde, target):
            self.check()
            next_used = used + int(mandatory or e > 0)
            if next_used > p.quota:
                continue

            next0, c0 = self.transition(
                lots, due + e, demands[0], terminal
            )
            next1, c1 = self.transition(
                lots, due + e, demands[1], terminal
            )

            immediate = (
                (w >> 1) * (c0 + c1)
                + w * (
                    e * p.exp[i]
                    + (p.efee if e and not mandatory else 0)
                )
            )

            for r, price in regs:
                self.steps += 1
                if not (self.steps & 63):
                    self.check()

                cost = immediate + w * price
                future = pipe[1:] + (r,)

                if not terminal:
                    left = self.value(
                        2 * b + 1, next0, future, next_used
                    )
                    if left >= self.inf:
                        continue

                    right = self.value(
                        2 * b + 2, next1, future, next_used
                    )
                    if right >= self.inf:
                        continue
                    cost += left + right

                if cost < best:
                    best = cost
                    chosen = (r, e, next0, next1, future, next_used)

        self.memo[key] = best
        if chosen is not None:
            self.actions[key] = chosen
        return best

    def run(self):
        p, i = self.p, self.i
        root = self.root
        t = p.depth[root]
        initial, used = p.cache[root][:2]

        # Recover every shipment already placed by an ancestor.
        pending = []
        for h in range(self.L):
            self.check()
            distance = p.lead[i] - h
            if distance <= t:
                ancestor = ((root + 1) >> distance) - 1
                pending.append(p.R[ancestor][i])
            else:
                pending.append(0)

        start = (root, initial[i], tuple(pending), used)
        if self.value(*start) >= self.inf:
            return False

        patch = {}
        stack = [start]
        while stack:
            self.check()
            state = stack.pop()
            b = state[0]
            r, e, next0, next1, pipe, count = self.actions[state]

            if r != p.R[b][i] or e != p.E[b][i]:
                rr, ee = p.R[b].copy(), p.E[b].copy()
                rr[i], ee[i] = r, e
                patch[b] = (rr, ee)

            if 2 * b + 1 < p.B:
                stack.append((2 * b + 1, next0, pipe, count))
                stack.append((2 * b + 2, next1, pipe, count))

        self.check()
        return bool(patch) and p.commit_patch(root, patch)


class _AdaptiveOptimizer:
    def __init__(self, p, cp, stop):
        self.p = p
        self.cp = cp
        self.stop = stop
        self.rng = random.Random(20260417)
        self.seed = 13579
        self.attempts = {}
        self.certified = set()
        self.last_gain = {}
        self.generation = 0
        self.build_rate = 0.000075
        self.full_attempted = False

    def remaining(self):
        return self.stop - time.monotonic()

    def size(self, root, items):
        p = self.p
        levels = p.T - p.depth[root]
        n = (1 << levels) - 1
        hs = sum(p.H[i] for i in items)
        return n, n * len(items), n * (hs + len(items))

    def attempt(self, root, items, budget, global_run=False):
        p = self.p
        items = tuple(sorted(items))

        if not items:
            return False, False

        n, lines, complexity = self.size(root, items)
        if complexity > 65000 or lines > 13500:
            return False, False

        remaining = self.remaining()
        if remaining < 0.18:
            return False, False

        budget = min(budget, remaining)
        if budget < 0.12:
            return False, False

        estimate = self.build_rate * complexity

        if (
            not global_run
            and estimate > 0.80 * budget
            and complexity > 2000
        ):
            return False, False

        before = time.monotonic()
        construction_end = min(
            self.stop - 0.10,
            before + max(
                0.10, budget * (0.47 if global_run else 0.52)
            )
        )

        self.seed += 37
        key = (root, items)
        self.attempts[key] = self.attempts.get(key, 0) + 1
        old = p.best

        try:
            model = _ExtensiveModel(
                p, self.cp, root, items, construction_end, self.seed
            )

            built = model.build()
            elapsed = time.monotonic() - before

            if complexity:
                observed = elapsed / complexity
                self.build_rate = (
                    0.75 * self.build_rate + 0.25 * observed
                )

            if not built:
                self.certified.add((self.generation, key))
                return False, True

            solver_time = min(
                budget - elapsed, self.remaining() - 0.15
            )
            if solver_time < 0.04:
                return False, False

            improved, optimal = model.solve(solver_time, self.stop)

            if improved:
                self.generation += 1
                self.last_gain[key] = old - p.best

            if optimal:
                self.certified.add((self.generation, key))

            return improved, optimal

        except _StopSearch:
            if self.remaining() <= 0.15:
                raise

            elapsed = time.monotonic() - before
            if complexity:
                self.build_rate = max(
                    self.build_rate, 1.1 * elapsed / complexity
                )

            return False, False

        except Exception:
            return False, False

    def global_solve(self):
        p = self.p
        items = tuple(p.I)
        n, lines, complexity = self.size(0, items)
        rem = self.remaining()

        if (
            rem < 0.5
            or lines > 7500
            or complexity > 34000
            or n * sum(p.H) > 36000
        ):
            return False

        self.full_attempted = True

        if lines <= 80 and complexity <= 450:
            fraction = 0.91
        elif lines <= 400 and complexity <= 2200:
            fraction = 0.62
        elif lines <= 1800:
            fraction = 0.39
        else:
            fraction = 0.26

        _, optimal = self.attempt(
            0, items, max(0.25, rem * fraction), global_run=True
        )
        return optimal

    def roots_at(self, levels):
        p = self.p
        depth = max(0, p.T - levels)
        return range(
            (1 << depth) - 1,
            (1 << (depth + 1)) - 1
        )

    def rank(self, root, items):
        p = self.p
        rec = p.cache[root]
        key = (root, items)
        attempts = self.attempts.get(key, 0)
        pressure = rec[5]
        cost = max(0, rec[4])
        quota = p.quota - rec[1]
        size = (1 << (p.T - p.depth[root])) - 1

        score = (
            pressure + 0.15 * cost + 1.0
        ) / (size ** 0.45)

        score *= 1.0 + 0.05 * quota
        score += 0.35 * self.last_gain.get(key, 0)
        score /= (1.0 + attempts) ** 1.15

        return score * self.rng.uniform(0.88, 1.12)

    def group_options(self):
        p = self.p
        options = []
        seen = set()

        for s in p.active_suppliers:
            p.check(self.stop)
            group = tuple(p.groups[s])
            if group and len(group) < p.N and group not in seen:
                options.append(group)
                seen.add(group)

        priority = sorted(
            p.I,
            key=lambda i: (
                p.lost[i] * p.pack[i] - min(p.reg[i], p.exp[i]),
                p.lost[i] / max(1, p.vol[i])
            ),
            reverse=True
        )

        width = max(1, min(4, p.N // 3))

        for k in range(0, len(priority), width):
            p.check(self.stop)
            group = tuple(sorted(priority[k:k + width]))

            if group and len(group) < p.N and group not in seen:
                options.append(group)
                seen.add(group)

        if len(options) > 24:
            options = options[:12] + self.rng.sample(options[12:], 12)

        return options

    def policy_sweep(self, seconds, wide=False):
        p = self.p
        if seconds < 0.2 or p.T < 2:
            return

        until = min(self.stop - 0.12, time.monotonic() + seconds)
        if until <= time.monotonic():
            return

        # High lost-sales exposure and low computational complexity
        # make a product an attractive first optimization candidate.
        priority = []
        for i in p.I:
            p.check(until)
            margin = (
                p.lost[i] * p.pack[i]
                - min(p.reg[i] - p.rebate[p.supplier[i]], p.exp[i])
            )
            score = (
                max(1, margin)
                + 0.30 * p.waste[i] * p.pack[i]
            ) / (
                max(1, p.pv[i]) ** 0.40
                * (1 + p.lead[i]) ** 0.35
            )
            priority.append((score * self.rng.uniform(0.90, 1.10), i))

        priority.sort(reverse=True)
        queue = []
        serial = 0

        for score, i in priority:
            p.check(until)
            # Longer pipelines produce more distinct DP states.
            levels = min(
                p.T,
                6 if p.lead[i] <= 1 else
                5 if p.lead[i] <= 2 else 4
            )
            if wide:
                levels = max(2, levels - 1)

            roots = self.roots_at(levels)
            if len(roots) > 64:
                roots = self.rng.sample(roots, 64)

            for root in roots:
                p.check(until)
                rec = p.cache[root]
                rank = score * (
                    1.0 + rec[5] / max(1, rec[4])
                )
                serial += 1
                heapq.heappush(
                    queue, (-rank, serial, root, i, levels)
                )

        while queue and time.monotonic() + 0.025 < until:
            p.check(until)
            neg_rank, _, root, i, levels = heapq.heappop(queue)
            remaining = until - time.monotonic()
            if remaining < 0.025:
                break

            share = remaining / max(1, min(24, len(queue) + 1))
            allowance = min(
                remaining,
                max(0.035, min(0.42 if wide else 0.30, 1.8 * share))
            )
            limit = min(until, time.monotonic() + allowance)
            before = p.best

            try:
                dp = _ItemPolicyDP(
                    p, i, root, limit, 8 if wide else 5
                )
                improved = dp.run()

                if improved:
                    self.generation += 1
                    key = (root, (i,))
                    self.last_gain[key] = before - p.best

            except _StopSearch:
                # An interrupted DP has made no partial policy changes.
                # Replace an oversized problem with independent children.
                if levels > 2 and time.monotonic() + 0.04 < until:
                    for child in (2 * root + 1, 2 * root + 2):
                        p.check(until)
                        if child < p.B:
                            serial += 1
                            heapq.heappush(
                                queue,
                                (
                                    neg_rank * 0.84, serial,
                                    child, i, levels - 1
                                )
                            )
            except Exception:
                continue

    def neighborhoods(self):
        p = self.p
        all_items = tuple(p.I)
        groups = self.group_options()
        avg_h = sum(p.H) / max(1, p.N)

        target = max(
            7, min(63, int(1350 / max(1, p.N * (avg_h + 1))))
        )
        levels = min(p.T, max(2, int(math.log2(target + 1))))

        if levels == p.T and p.T > 2 and self.full_attempted:
            levels -= 1

        rounds = 0
        stagnant = 0

        while self.remaining() > 0.25:
            p.check(self.stop)
            rounds += 1
            improved_round = False
            attempted_round = False
            candidates = []
            generation = self.generation

            choices = {levels}
            if rounds % 3 == 0:
                choices.add(min(p.T, levels + 1))
            if rounds % 4 == 0:
                choices.add(max(1, levels - 1))

            for lev in choices:
                p.check(self.stop)
                roots = self.roots_at(lev)

                if len(roots) > 3000:
                    roots = self.rng.sample(roots, 3000)

                for root in roots:
                    p.check(self.stop)
                    if root == 0 and self.full_attempted:
                        continue

                    key = (root, all_items)
                    if (generation, key) in self.certified:
                        continue

                    _, lines, complexity = self.size(root, all_items)
                    if lines > 6000 or complexity > 22000:
                        continue

                    rank = self.rank(root, all_items)
                    candidates.append(
                        (rank, root, all_items, False)
                    )

            if groups:
                selected_groups = groups.copy()
                self.rng.shuffle(selected_groups)

                for group in selected_groups[:min(8, len(groups))]:
                    p.check(self.stop)

                    group_cost = sum(p.H[i] + 1 for i in group)
                    max_nodes = max(
                        7, int(4200 / max(1, group_cost))
                    )
                    gl = min(
                        p.T, max(2, int(math.log2(max_nodes + 1)))
                    )

                    if rounds % 3 == 0:
                        gl = min(p.T, gl + 1)

                    roots = self.roots_at(gl)
                    if len(roots) > 100:
                        roots = self.rng.sample(roots, 100)

                    local = []

                    for root in roots:
                        p.check(self.stop)
                        key = (root, group)

                        if (generation, key) in self.certified:
                            continue

                        _, lines, complexity = self.size(root, group)
                        if lines > 5500 or complexity > 21000:
                            continue

                        rank = self.rank(root, group)
                        rank *= (
                            len(group) / max(1, p.N)
                        ) ** 0.45

                        if root == 0:
                            rank *= 1.35

                        local.append((rank, root, group, True))

                    candidates.extend(heapq.nlargest(3, local))

            if not candidates:
                break

            candidates.sort(reverse=True)
            top_subtrees = [c for c in candidates if not c[3]]
            top_groups = [c for c in candidates if c[3]]
            queue = []

            for k in range(8):
                p.check(self.stop)

                if k < len(top_subtrees):
                    queue.append(top_subtrees[k])

                if k % 2 == 0 and k // 2 < len(top_groups):
                    queue.append(top_groups[k // 2])

            if not queue:
                queue = candidates[:6]

            for _, root, group, is_group in queue:
                p.check(self.stop)
                rem = self.remaining()
                if rem < 0.22:
                    break

                key = (root, group)
                if (self.generation, key) in self.certified:
                    continue

                _, lines, complexity = self.size(root, group)

                if complexity <= 160:
                    allowance = 0.32
                elif complexity <= 650:
                    allowance = 0.68
                elif complexity <= 1800:
                    allowance = 1.2
                elif complexity <= 4500:
                    allowance = 2.1
                else:
                    allowance = 3.2

                if is_group:
                    allowance *= 1.22

                allowance *= 1.0 + min(
                    1.2, self.attempts.get(key, 0) * 0.22
                )
                allowance = min(
                    rem, max(
                        allowance, 2.4 * complexity * self.build_rate
                    )
                )

                if allowance < 0.15:
                    continue

                attempted_round = True
                improved, _ = self.attempt(
                    root, group, allowance
                )
                improved_round |= improved

            if improved_round:
                stagnant = 0
            else:
                stagnant += 1

            if not attempted_round:
                break

            if stagnant >= 2:
                if levels < p.T and rounds % 2:
                    levels += 1
                elif levels > 2:
                    levels -= 1

            if stagnant >= 4 and self.remaining() > 0.6:
                _, lines, complexity = self.size(0, all_items)

                if lines <= 6000 and complexity <= 26000:
                    _, optimal = self.attempt(
                        0, all_items, self.remaining() * 0.86,
                        global_run=True
                    )
                    if optimal:
                        return

                stagnant = 0
                if rounds > 16:
                    break

            if rounds > 80:
                break

    def run(self):
        if self.global_solve():
            return

        # First improve complete product policies without rebuilding
        # the extensive CP-SAT formulation for each product.
        if self.remaining() > 1.0:
            try:
                self.policy_sweep(
                    min(7.5, 0.24 * self.remaining()),
                    wide=False
                )
            except _StopSearch:
                pass
            except Exception:
                pass

        # Revisit products after capacity and discount changes.
        if self.remaining() > 4.0:
            try:
                self.policy_sweep(
                    min(4.5, 0.15 * self.remaining()),
                    wide=True
                )
            except _StopSearch:
                pass
            except Exception:
                pass

        # Retain joint neighborhoods for exchanges between products,
        # supplier activation changes and express-calendar changes.
        if self.remaining() > 0.25:
            self.neighborhoods()


def _improve(p, start):
    remaining = p.deadline - time.monotonic() - p.reserve

    if remaining <= 0.1 or not p.N or not p.B:
        return

    try:
        terminal_budget = min(
            1.9, max(0.08, 0.045 * remaining)
        )
        _terminal_pass(
            p,
            min(
                p.deadline - p.reserve,
                time.monotonic() + terminal_budget
            )
        )
    except Exception:
        pass

    remaining = p.deadline - time.monotonic() - p.reserve
    if remaining <= 0.2:
        return

    complexity = p.B * (sum(p.H) + p.N)

    if complexity < 2000:
        fraction = 0.045
    elif complexity < 25000:
        fraction = 0.11
    else:
        fraction = 0.21

    construction_end = min(
        p.deadline - p.reserve,
        time.monotonic() + min(
            9.0, max(0.12, fraction * remaining)
        )
    )

    variant = 0
    last_time = 0.0

    while variant < 5 and time.monotonic() < construction_end:
        p.check()

        if (
            variant
            and time.monotonic() + 1.1 * last_time >= construction_end
        ):
            break

        before = time.monotonic()

        try:
            _ConstructiveSearch(
                p, construction_end, variant
            ).run()
        except _StopSearch:
            break
        except Exception:
            pass

        last_time = time.monotonic() - before
        variant += 1

    if time.monotonic() + 0.3 < p.deadline - p.reserve:
        try:
            _terminal_pass(
                p,
                min(
                    p.deadline - p.reserve,
                    time.monotonic()
                    + max(0.15, min(1.3, 4.0 * p.sim_time))
                )
            )
        except Exception:
            pass

    if time.monotonic() + 0.45 >= p.deadline - p.reserve:
        return

    try:
        from ortools.sat.python import cp_model
    except Exception:
        return

    stop = p.deadline - p.reserve - 0.20

    if time.monotonic() + 0.20 < stop:
        try:
            optimizer = _AdaptiveOptimizer(p, cp_model, stop)
            optimizer.run()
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
    import argparse, json

    def _plain(value):
        if hasattr(value, "tolist"):  # numpy arrays and scalars
            return value.tolist()
        raise TypeError(f"{type(value).__name__} is not JSON serializable: return dicts, lists, str, int and float")

    parser = argparse.ArgumentParser()
    for name in ("--problem", "--instance", "--output", "--time-limit"):
        parser.add_argument(name, required=True)
    args = parser.parse_args()

    with open(args.instance) as file:
        instance = json.load(file)

    solution = solve(instance, int(args.time_limit))

    with open(args.output, "w") as file:
        json.dump(solution, file, default=_plain, allow_nan=False)
