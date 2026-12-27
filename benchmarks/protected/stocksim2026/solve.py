def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
import random
import math


class _Stop(Exception):
    pass


class _Data:
    def __init__(self, d):
        self.raw = d
        self.T = d["days"]
        self.B = (1 << self.T) - 1
        self.items = d["items"]
        self.N = len(self.items)
        self.C = d["cold_capacity"]
        self.A = d["regular_capacity"]
        self.E = d["express_capacity"]
        self.Q = d["express_days"]
        self.F = d["express_fee"]
        self.D = d["demand"]
        self.sup = d["suppliers"]
        self.p = [a["pack"] for a in self.items]
        self.v = [a["volume"] for a in self.items]
        self.w = [a["pack"] * a["volume"] for a in self.items]
        self.lead = [a["lead"] for a in self.items]
        self.minimum = [max(1, a["minimum"]) for a in self.items]
        self.s = [a["supplier"] for a in self.items]
        self.r = [a["regular"] for a in self.items]
        self.e = [a["express"] for a in self.items]
        self.h = [a["hold"] for a in self.items]
        self.g = [a["expire"] for a in self.items]
        self.u = [a["lost"] for a in self.items]
        self.H = [len(a["initial"]) for a in self.items]
        self.initial = [tuple(a["initial"]) for a in self.items]
        self.groups = [[] for _ in self.sup]
        for i, s in enumerate(self.s):
            self.groups[s].append(i)
        self.groups = [(s, a) for s, a in enumerate(self.groups) if a]


def _validate(a, R, X, deadline):
    """Independent replay using ordinary age-class quantities, not prefix states."""
    B, N, T = a.B, a.N, a.T
    if type(R) is not list or type(X) is not list:
        return None
    if len(R) != B or len(X) != B:
        return None
    total = 0
    stack = [(0, 0, a.initial, 0)] if B else []
    count = 0
    while stack:
        b, t, opening, used = stack.pop()
        count += 1
        if count % 128 == 0 and time.monotonic() >= deadline:
            raise _Stop()
        rr, xx = R[b], X[b]
        if type(rr) is not list or type(xx) is not list:
            return None
        if len(rr) != N or len(xx) != N:
            return None
        rv = ev = cold = order = 0
        packs = {}
        pre = []
        active = False
        for i in range(N):
            q, x = rr[i], xx[i]
            if type(q) is not int or type(x) is not int or q < 0 or x < 0:
                return None
            l = a.lead[i]
            if q:
                if q < a.minimum[i] or t + l >= T:
                    return None
                rv += q * a.w[i]
                order += q * a.r[i]
                s = a.s[i]
                packs[s] = packs.get(s, 0) + q
            if x:
                active = True
                ev += x * a.w[i]
                order += x * a.e[i]
            due = R[((b + 1) >> l) - 1][i] if t >= l else 0
            fresh = (due + x) * a.p[i]
            lots = list(opening[i])
            lots[-1] += fresh
            cold += sum(lots) * a.v[i]
            pre.append(lots)
        if rv > a.A[t] or ev > a.E[t] or cold > a.C:
            return None
        used += int(active)
        if used > a.Q:
            return None
        if active:
            order += a.F
        for s, q in packs.items():
            supplier = a.sup[s]
            order += supplier["fee"]
            if q >= supplier["threshold"]:
                order -= q * supplier["rebate"]
        weight = 1 << (T - t)
        total += weight * order
        last = t + 1 == T
        for edge in (2 * b, 2 * b + 1):
            d = a.D[edge]
            cost = 0
            child = []
            for i in range(N):
                need = d[i]
                lots = pre[i]
                survive = []
                held = 0
                expired = 0
                for k, amount in enumerate(lots):
                    if need >= amount:
                        need -= amount
                        left = 0
                    else:
                        left = amount - need
                        need = 0
                    if k == 0:
                        expired = left
                    else:
                        survive.append(left)
                        held += left
                cost += need * a.u[i] + expired * a.g[i] + held * a.h[i]
                if last:
                    cost += held * a.g[i]
                else:
                    survive.append(0)
                    child.append(tuple(survive))
            total += (weight >> 1) * cost
            if not last:
                stack.append((edge + 1, t + 1, child, used))
    return int(total)


def _answer(R, X, cost):
    return {"regular": R, "express": X, "objective_value": int(cost)}


def _copy_matrix(m):
    return [row[:] for row in m]


def _prefix(lots):
    result = []
    n = 0
    for q in lots:
        n += q
        result.append(n)
    return tuple(result)


def _age(z, d):
    """Cumulative inventory after compulsory FEFO consumption and aging."""
    expired = max(0, z[0] - d)
    if len(z) == 1:
        return (0,)
    q = [max(0, x - d) - expired for x in z[1:]]
    q.append(q[-1])
    return tuple(q)


def _edge_cost(a, i, z, d, last):
    left = max(0, z[-1] - d)
    expired = max(0, z[0] - d)
    held = left - expired
    return (max(0, d - z[-1]) * a.u[i] + expired * a.g[i]
            + held * a.h[i] + (held * a.g[i] if last else 0))


def _purchase(a, row, express):
    if express:
        return sum(q * a.e[i] for i, q in enumerate(row)) + (a.F if any(row) else 0)
    totals = {}
    c = 0
    for i, q in enumerate(row):
        if q:
            c += q * a.r[i]
            s = a.s[i]
            totals[s] = totals.get(s, 0) + q
    for s, q in totals.items():
        p = a.sup[s]
        c += p["fee"]
        if q >= p["threshold"]:
            c -= q * p["rebate"]
    return c


# EVOLVE-BLOCK-START

def _level_nodes(root, distance):
    lo = (root + 1) << distance
    return range(lo - 1, lo - 1 + (1 << distance))


def _subtree(root, height):
    for d in range(height):
        yield from _level_nodes(root, d)


def _quick_policy(a, end):
    """A low-overhead, zero-sales-envelope construction for large trees."""
    N, B = a.N, a.B
    R = [[0] * N for _ in range(B)]
    X = [[0] * N for _ in range(B)]
    stack = [(0, 0, a.initial, 0)]
    while stack:
        if time.monotonic() >= end:
            break
        b, t, opening, used = stack.pop()
        rem = a.T - t
        space = [a.C] * rem
        pre = []
        pending = [0] * N
        for i in range(N):
            l = a.lead[i]
            due = R[((b + 1) >> l) - 1][i] if t >= l else 0
            lots = list(opening[i])
            lots[-1] += due * a.p[i]
            pre.append(lots)
            for j, q in enumerate(lots):
                if q:
                    vol = q * a.v[i]
                    for k in range(min(rem, j + 1)):
                        space[k] -= vol
            for k in range(1, min(l, rem)):
                back = l - k
                if back <= t:
                    q = R[((b + 1) >> back) - 1][i]
                    if q:
                        pending[i] += q * a.p[i]
                        vol = q * a.w[i]
                        for z in range(k, min(rem, k + a.H[i])):
                            space[z] -= vol

        candidates = []
        for i in range(N):
            p, w = a.p[i], a.w[i]
            stock = sum(pre[i])
            d0, d1 = a.D[2 * b][i], a.D[2 * b + 1][i]
            if used < a.Q and a.E[t] >= w:
                need = max(0, (d0 + d1 + 1) // 2 - stock)
                q = min(a.E[t] // w, (need + p - 1) // p)
                if q:
                    gain = (min(max(0, d0 - stock), q * p)
                            + min(max(0, d1 - stock), q * p)) * a.u[i] / 2
                    gain -= q * a.e[i]
                    if gain > 0:
                        candidates.append((gain / (q * w), 1, i, q, gain))
            l = a.lead[i]
            if l < rem and a.A[t] >= w * a.minimum[i]:
                nodes = _level_nodes(b, l)
                sample = min(4, len(nodes))
                avg = 0
                for j in range(sample):
                    z = nodes[(j * len(nodes)) // sample]
                    avg += a.D[2 * z][i] + a.D[2 * z + 1][i]
                avg /= (2 * sample)
                residual = max(0, stock + pending[i] - l * (d0 + d1) / 2)
                need = max(0.0, avg - residual)
                if need > 0:
                    q = max(a.minimum[i], int(need / p + 0.55))
                    q = min(q, a.A[t] // w)
                    if q >= a.minimum[i]:
                        gain = min(need, q * p) * a.u[i] - q * a.r[i]
                        if gain > 0:
                            candidates.append((gain / (q * w), 0, i, q, gain))
        candidates.sort(reverse=True)
        caps = [a.A[t], a.E[t]]
        express_gain = 0.0
        for _, mode, i, q, gain in candidates:
            start = 0 if mode else a.lead[i]
            finish = min(rem, start + a.H[i])
            w = a.w[i]
            take = min(q, caps[mode] // w, min(space[start:finish]) // w)
            if take < (1 if mode else a.minimum[i]):
                continue
            caps[mode] -= take * w
            for k in range(start, finish):
                space[k] -= take * w
            if mode:
                X[b][i] = take
                express_gain += gain * take / q
            else:
                R[b][i] = take
        if express_gain <= a.F:
            X[b] = [0] * N
        if any(X[b]):
            used += 1
            for i, q in enumerate(X[b]):
                pre[i][-1] += q * a.p[i]
        if rem > 1:
            for edge in (2 * b + 1, 2 * b):
                child = []
                for i in range(N):
                    d = a.D[edge][i]
                    old = pre[i]
                    survive = []
                    for k, n in enumerate(old):
                        take = min(d, n)
                        d -= take
                        if k:
                            survive.append(n - take)
                    survive.append(0)
                    child.append(tuple(survive))
                stack.append((edge + 1, t + 1, child, used))
    return R, X


class _Plan:
    """
    Exact inventory cache. Each trial changes only one product, from the
    delivery frontier until its state rejoins the cached trajectory.
    """
    def __init__(self, a, R, X, score, end):
        self.a = a
        self.R = R
        self.X = X
        self.score = score
        self.end = end
        self.pre = [None] * a.B
        self.free = [0] * a.B
        self.active = [int(any(row)) for row in X]
        self.ticks = 0
        self.journal = None
        initial = [_prefix(q) for q in a.initial]
        for b in range(a.B):
            if b % 64 == 0:
                self.check()
            t = (b + 1).bit_length() - 1
            zrow = []
            cold = 0
            if b:
                parent = (b - 1) >> 1
                old = self.pre[parent]
                demand = a.D[b - 1]
            for i in range(a.N):
                z = _age(old[i], demand[i]) if b else initial[i]
                l = a.lead[i]
                q = X[b][i]
                if t >= l:
                    q += R[((b + 1) >> l) - 1][i]
                if q:
                    z = z[:-1] + (z[-1] + q * a.p[i],)
                zrow.append(z)
                cold += z[-1] * a.v[i]
            self.pre[b] = zrow
            self.free[b] = a.C - cold

    def check(self):
        if time.monotonic() >= self.end:
            raise _Stop()

    def effect(self, b, i, delta, express):
        """Return exact weighted operating-cost delta and all changed states."""
        if delta == 0:
            return 0, 0, ()
        a = self.a
        l = 0 if express else a.lead[i]
        t0 = (b + 1).bit_length() - 1 + l
        units = delta * a.p[i]
        changes = []
        cost = tail_lost = 0
        pre = self.pre
        v = a.v[i]
        for z0 in _level_nodes(b, l):
            x = pre[z0][i]
            new = x[:-1] + (x[-1] + units,)
            stack = [(z0, t0, new)]
            while stack:
                self.ticks += 1
                if self.ticks % 512 == 0:
                    self.check()
                z, t, y = stack.pop()
                old = pre[z][i]
                if old == y:
                    continue
                dv = (y[-1] - old[-1]) * v
                changes.append((z, y, dv))
                last = t + 1 == a.T
                weight = 1 << (a.T - t - 1)
                for edge in (2 * z, 2 * z + 1):
                    d = a.D[edge][i]
                    diff = (_edge_cost(a, i, y, d, last)
                            - _edge_cost(a, i, old, d, last))
                    cost += weight * diff
                    if t > t0:
                        tail_lost += weight * a.u[i] * (
                            max(0, d - y[-1]) - max(0, d - old[-1]))
                    if not last:
                        oy = _age(old, d)
                        ny = _age(y, d)
                        if ny != oy:
                            c = edge + 1
                            fresh = pre[c][i][-1] - oy[-1]
                            if fresh:
                                ny = ny[:-1] + (ny[-1] + fresh,)
                            stack.append((c, t + 1, ny))
        return cost, tail_lost, changes

    def evaluate(self, b, mode, newrow):
        oldrow = self.X[b] if mode else self.R[b]
        if oldrow == newrow:
            return 0, []
        a = self.a
        t = (b + 1).bit_length() - 1
        wt = 1 << (a.T - t)
        cost = wt * (_purchase(a, newrow, mode) - _purchase(a, oldrow, mode))
        effects = []
        impact = {}
        for i, q in enumerate(newrow):
            if q != oldrow[i]:
                dc, _, changes = self.effect(b, i, q - oldrow[i], mode)
                cost += dc
                effects.append((i, changes))
                for z, _, dv in changes:
                    impact[z] = impact.get(z, 0) + dv
        if any(dv > self.free[z] for z, dv in impact.items()):
            return None
        return cost, effects

    def install(self, b, mode, newrow, trial):
        dc, effects = trial
        oldrow = self.X[b] if mode else self.R[b]
        if oldrow == newrow:
            return
        undo = [] if self.journal is not None else None
        for i, changes in effects:
            for z, new, dv in changes:
                if undo is not None:
                    undo.append((z, i, self.pre[z][i], dv))
                self.pre[z][i] = new
                self.free[z] -= dv
        if self.journal is not None:
            self.journal.append((b, mode, oldrow, dc, undo))
        if mode:
            self.X[b] = newrow
            self.active[b] = int(any(newrow))
        else:
            self.R[b] = newrow
        self.score += dc

    def rollback(self):
        if self.journal is None:
            return
        for b, mode, row, dc, undo in reversed(self.journal):
            for z, i, old, dv in reversed(undo):
                self.pre[z][i] = old
                self.free[z] += dv
            if mode:
                self.X[b] = row
                self.active[b] = int(any(row))
            else:
                self.R[b] = row
            self.score -= dc
        self.journal = None

    def quota_before(self, b):
        n = 0
        while b:
            b = (b - 1) >> 1
            n += self.active[b]
        return self.a.Q - n

    def quota_tree(self):
        m = self.active[:]
        for b in range((self.a.B - 1) // 2 - 1, -1, -1):
            m[b] += max(m[2 * b + 1], m[2 * b + 2])
        return m


def _counts(plan, b, i, mode, cap, thorough):
    a = plan.a
    old = plan.X[b][i] if mode else plan.R[b][i]
    lo = 1 if mode else a.minimum[i]
    upper = min(cap, a.C) // a.w[i]
    l = 0 if mode else a.lead[i]
    if upper < lo:
        return [0]
    nodes = _level_nodes(b, l)
    n = min(len(nodes), 12 if thorough else 4)
    shortages = []
    p = a.p[i]
    for j in range(n):
        z = nodes[(j * len(nodes)) // n]
        stock = plan.pre[z][i][-1] - old * p
        shortages.append(max(0, a.D[2 * z][i] - stock))
        shortages.append(max(0, a.D[2 * z + 1][i] - stock))
    avg = sum(shortages) / len(shortages)
    mx = max(shortages)
    useful = max(lo, (mx + p - 1) // p)
    if not mode:
        s = a.sup[a.s[i]]
        useful = max(useful, min(s["threshold"], max(lo, useful + 3)))
    useful = min(upper, max(old, useful + (2 if thorough else 1)))
    if useful <= (10 if thorough else 5):
        return [0] + list(range(lo, useful + 1))
    candidates = {0, lo, old, old - 1, old + 1, useful,
                  int(avg // p), int(avg // p) + 1, (mx + p - 1) // p}
    if thorough:
        candidates.update((lo + 1, old + 2, old - 2, useful - 1))
        for x in shortages[:8]:
            candidates.add((x + p - 1) // p)
    if not mode:
        s = a.sup[a.s[i]]
        threshold = s["threshold"]
        candidates.add(threshold)
        if threshold <= upper:
            candidates.add(threshold - 1)
        if s["rebate"] > a.r[i]:
            candidates.add(upper)
    return [q for q in sorted(candidates) if q == 0 or lo <= q <= upper]


def _trim(labels, limit):
    if len(labels) <= limit:
        return labels
    entries = list(labels.items())
    entries.sort(key=lambda x: (x[1][0], x[0]))
    result = dict(entries[:max(1, limit * 3 // 4)])
    by_size = sorted(entries, key=lambda x: (x[0], x[1][0]))
    step = max(1, len(by_size) // max(1, limit // 4))
    for k in range(0, len(by_size), step):
        key, val = by_size[k]
        result[key] = val
        if len(result) >= limit:
            break
    return result


def _row_dp(plan, b, mode, options, cap, limit, prices=None):
    """Sparse grouped multiple-choice knapsack, with exact all-units rebates."""
    a = plan.a
    wt = 1 << (a.T - ((b + 1).bit_length() - 1))
    groups = [(0, list(range(a.N)))] if mode else a.groups
    labels = {0: (0.0, None)}
    work = 0
    for s, members in groups:
        if not mode:
            supplier = a.sup[s]
            fee = supplier["fee"] * wt
            rebate = supplier["rebate"] * wt
            threshold = max(1, supplier["threshold"])
        else:
            fee = a.F * wt
            rebate = 0
            threshold = 1
        states = {(v, 0): val for v, val in labels.items()}
        for i in members:
            nxt = {}
            w = a.w[i]
            opts = options[i]
            extra = prices[i] if prices is not None else None
            for (v, count), (score, link) in states.items():
                for k, opt in enumerate(opts):
                    q, value = opt[0], opt[1]
                    nv = v + q * w
                    if nv > cap:
                        continue
                    nc = min(threshold, count + q)
                    ns = score + value
                    if extra is not None:
                        ns += extra[k]
                    if q:
                        if count == 0:
                            ns += fee
                        if count == threshold:
                            ns -= q * rebate
                        elif count + q >= threshold:
                            ns -= (count + q) * rebate
                    key = (nv, nc)
                    prev = nxt.get(key)
                    if prev is None or ns < prev[0]:
                        nxt[key] = (ns, (link, i, k))
                work += len(opts)
                if work >= 4096:
                    plan.check()
                    work = 0
            states = _trim(nxt, limit)
        labels = {}
        for (vol, count), val in states.items():
            old = labels.get(vol)
            if old is None or val[0] < old[0]:
                labels[vol] = val
        labels = _trim(labels, limit)
    if not labels:
        return None
    _, link = min(labels.values(), key=lambda val: val[0])
    choices = [0] * a.N
    while link is not None:
        link, i, k = link
        choices[i] = k
    return choices


def _assemble(plan, b, mode, options, choices):
    a = plan.a
    old = plan.X[b] if mode else plan.R[b]
    row = [options[i][k][0] for i, k in enumerate(choices)]
    t = (b + 1).bit_length() - 1
    wt = 1 << (a.T - t)
    dc = wt * (_purchase(a, row, mode) - _purchase(a, old, mode))
    impact = {}
    effects = []
    for i, k in enumerate(choices):
        q, _, cost, changes = options[i][k]
        if q != old[i]:
            dc += cost
            effects.append((i, changes))
            for z, _, dv in changes:
                impact[z] = impact.get(z, 0) + dv
    violations = {z: v - plan.free[z] for z, v in impact.items()
                  if v > plan.free[z]}
    return row, (dc, effects), violations


def _repair_choices(plan, b, mode, options, choices, violations):
    """Remove increments until every affected delivery history fits."""
    old = plan.X[b] if mode else plan.R[b]
    choices = choices[:]
    for _ in range(min(40, 2 * plan.a.N + 4)):
        if not violations:
            break
        plan.check()
        best = None
        for i, k in enumerate(choices):
            q, val, _, changes = options[i][k]
            if q <= old[i]:
                continue
            current = {z: dv for z, _, dv in changes if z in violations}
            if not current:
                continue
            for j, opt in enumerate(options[i]):
                if opt[0] >= q or opt[0] < old[i]:
                    continue
                residual = {z: dv for z, _, dv in opt[3] if z in violations}
                relief = sum(min(violations[z], max(0, dv - residual.get(z, 0)))
                             for z, dv in current.items())
                if relief:
                    key = ((opt[1] - val) / relief, -relief, i, j)
                    if best is None or key < best:
                        best = key
        if best is None:
            break
        choices[best[2]] = best[3]
        row, trial, violations = _assemble(plan, b, mode, options, choices)
        if not violations:
            return row, trial
    return None


def _opt_row(plan, b, mode, tail_discount=0.0, thorough=False,
             rng=None, noise=0.0):
    """Propose a row from exact item effects; certify the combined cold profile."""
    a = plan.a
    t = (b + 1).bit_length() - 1
    old = plan.X[b] if mode else plan.R[b]
    cap = a.E[t] if mode else a.A[t]
    if mode:
        cap = min(cap, plan.free[b] + sum(q * a.w[i] for i, q in enumerate(old)))
    if cap <= 0 or (not mode and t + 1 == a.T):
        return None
    wt = 1 << (a.T - t)
    options = []
    total_states = 0
    for i in range(a.N):
        if i % 8 == 0:
            plan.check()
        if not mode and t + a.lead[i] >= a.T:
            options.append([(0, 0.0, 0, ())])
            continue
        counts = _counts(plan, b, i, mode, cap, thorough)
        if old[i] not in counts:
            counts.append(old[i])
            counts.sort()
        price = a.e[i] if mode else a.r[i]
        opts = []
        for q in counts:
            dc, tail, changes = plan.effect(b, i, q - old[i], mode)
            value = dc - tail_discount * tail + q * price * wt
            if rng is not None and noise:
                value += (rng.random() - 0.5) * noise * wt * q * a.p[i] * a.u[i]
            opts.append((q, value, dc, changes))
            total_states += len(changes)
        options.append(opts)
        if total_states > 550000:
            return None

    if a.N > 100:
        limit = 24
    elif thorough:
        limit = 1100 if a.N <= 12 else 350
    else:
        limit = 180 if a.N <= 16 else 65
    choices = _row_dp(plan, b, mode, options, cap, limit)
    if choices is None:
        return None
    row, trial, violations = _assemble(plan, b, mode, options, choices)
    best = None
    if not violations and trial[0] < 0:
        best = (row, trial)
    if violations:
        repaired = _repair_choices(plan, b, mode, options, choices, violations)
        if repaired is not None and repaired[1][0] < 0:
            best = repaired
        # Lagrange prices for cold-space bottlenecks, followed by exact replay.
        if thorough or len(violations) <= 32:
            prices = [[0.0] * len(opts) for opts in options]
            for iteration in range(3 if thorough else 1):
                plan.check()
                for i, opts in enumerate(options):
                    for k, opt in enumerate(opts):
                        pressure = 0
                        for z, _, dv in opt[3]:
                            if z in violations:
                                tw = 1 << (a.T - ((z + 1).bit_length() - 1))
                                pressure += dv * tw
                        prices[i][k] += pressure * (1.0 + iteration) * (
                            a.u[i] / max(1, a.v[i]))
                choices = _row_dp(plan, b, mode, options, cap, limit, prices)
                if choices is None:
                    break
                row, trial, violations = _assemble(plan, b, mode, options, choices)
                if not violations:
                    if trial[0] < 0 and (best is None or trial[0] < best[1][0]):
                        best = (row, trial)
                    break
    return best


def _regular_pass(plan, root, height, discount, thorough, reverse=False,
                  rng=None, noise=0.0):
    order = range(height - 2, -1, -1) if reverse else range(height - 1)
    n = 0
    for d in order:
        for b in _level_nodes(root, d):
            plan.check()
            candidate = _opt_row(plan, b, False, discount, thorough, rng, noise)
            if candidate is not None:
                plan.install(b, False, candidate[0], candidate[1])
                n += 1
    return n


def _express_antichain(plan, root, height, thorough=False, discount=0.0):
    """Choose a maximum-benefit antichain of new express activations."""
    a = plan.a
    if a.Q <= 0:
        return 0
    available = plan.quota_before(root)
    if available <= 0:
        return 0
    subtree_max = {}
    benefit = {}
    selected = {}
    for d in range(height - 1, -1, -1):
        for b in _level_nodes(root, d):
            plan.check()
            left, right = 2 * b + 1, 2 * b + 2
            active_below = max(subtree_max.get(left, 0), subtree_max.get(right, 0))
            subtree_max[b] = active_below + plan.active[b]
            below = benefit.get(left, 0) + benefit.get(right, 0)
            benefit[b] = below
            if plan.active[b]:
                continue
            if active_below >= plan.quota_before(b):
                continue
            cand = _opt_row(plan, b, True, discount, thorough)
            if cand is not None and -cand[1][0] > below:
                # Store decisions only; the antichain has disjoint subtrees.
                selected[b] = cand[0]
                benefit[b] = -cand[1][0]
    stack = [root]
    changed = 0
    while stack:
        plan.check()
        b = stack.pop()
        if b in selected:
            row = selected[b]
            trial = plan.evaluate(b, True, row)
            if trial is not None and trial[0] < 0:
                plan.install(b, True, row, trial)
                changed += 1
        elif 2 * b + 1 < a.B:
            stack.extend((2 * b + 2, 2 * b + 1))
    return changed


def _express_pass(plan, root, height, thorough):
    if plan.a.Q <= 0:
        return 0
    mx = {}
    changed = 0
    for d in range(height - 1, -1, -1):
        for b in _level_nodes(root, d):
            plan.check()
            below = max(mx.get(2 * b + 1, 0), mx.get(2 * b + 2, 0))
            if plan.active[b] or plan.quota_before(b) > below:
                candidate = _opt_row(plan, b, True, 0.0, thorough)
                if candidate is not None:
                    plan.install(b, True, candidate[0], candidate[1])
                    changed += 1
            mx[b] = plan.active[b] + below
    return changed


def _destroy_rebuild(plan, root, height, rng, kind):
    """Transactional subtree diversification; accepted only on strict gain."""
    a = plan.a
    oldscore = plan.score
    plan.journal = []
    zero = [0] * a.N
    try:
        nodes = list(_subtree(root, height))
        chosen = rng.randrange(len(a.groups)) if a.groups else 0
        supplier = a.groups[chosen][0] if a.groups else -1
        for b in nodes:
            plan.check()
            if kind in (0, 1, 3, 4) and plan.active[b]:
                trial = plan.evaluate(b, True, zero)
                if trial is not None:
                    plan.install(b, True, zero[:], trial)
            if kind in (1, 2, 3, 4) and any(plan.R[b]):
                if kind == 2:
                    row = [0 if a.s[i] == supplier else q
                           for i, q in enumerate(plan.R[b])]
                elif kind == 3:
                    row = [0 if rng.random() < 0.55 else q for q in plan.R[b]]
                elif kind == 4 and b != root:
                    continue
                else:
                    row = zero[:]
                if row != plan.R[b]:
                    trial = plan.evaluate(b, False, row)
                    if trial is not None:
                        plan.install(b, False, row, trial)
        discount = rng.choice((0.0, 0.25, 0.5, 0.75))
        if kind != 0:
            _regular_pass(plan, root, height, discount, False,
                          rng.random() < 0.25, rng, 0.15)
        if a.Q:
            for _ in range(min(a.Q, height)):
                if not _express_antichain(plan, root, height, False, 0.15):
                    break
        _regular_pass(plan, root, height, 0.0, True, True)
        _express_pass(plan, root, height, True)
        if plan.score < oldscore:
            plan.journal = None
            return True
        plan.rollback()
        return False
    except Exception:
        plan.rollback()
        raise


def _cp_repair(a, R, X, root, end, seconds, cp):
    """Exact conditional suffix model. Ancestor orders and quota are fixed."""
    t0 = (root + 1).bit_length() - 1
    height = a.T - t0
    size = (1 << height) - 1
    if size * (sum(a.H) + 3 * a.N) > 12500:
        return None
    if a.C > 10**8 or a.T > 23:
        return None
    if time.monotonic() + 0.08 >= end:
        return None
    nodes = list(_subtree(root, height))
    node_set = set(nodes)
    ancestors = []
    z = root
    while z:
        z = (z - 1) // 2
        ancestors.append(z)
    ancestors.reverse()
    used = sum(int(any(X[z])) for z in ancestors)
    opening = [_prefix(lots) for lots in a.initial]
    for j, b in enumerate(ancestors):
        nxt = ancestors[j + 1] if j + 1 < len(ancestors) else root
        t = (b + 1).bit_length() - 1
        for i in range(a.N):
            l = a.lead[i]
            q = X[b][i]
            if t >= l:
                q += R[((b + 1) >> l) - 1][i]
            p = opening[i]
            p = p[:-1] + (p[-1] + q * a.p[i],)
            opening[i] = _age(p, a.D[nxt - 1][i])

    model = cp.CpModel()
    regular = {}
    express = {}
    used_at = {}
    inherited = {root: opening}
    objective = []

    def iv(ub):
        return model.new_int_var(0, int(ub), "")

    def bv():
        return model.new_bool_var("")

    def positive_part(x, upper):
        if isinstance(x, int):
            return max(0, x)
        if upper <= 0:
            return 0
        y = iv(upper)
        model.add_max_equality(y, [0, x])
        return y

    for idx, b in enumerate(nodes):
        if idx % 4 == 0 and time.monotonic() + 0.07 >= end:
            return None
        t = (b + 1).bit_length() - 1
        weight = 1 << (a.T - t)
        capr, cape = a.A[t], a.E[t]
        rr, xx = [], []
        regular_bounds = []
        express_bounds = []
        for i in range(a.N):
            ur = min(capr, a.C) // a.w[i] if t + a.lead[i] < a.T else 0
            ue = min(cape, a.C) // a.w[i] if used < a.Q else 0
            if ur < a.minimum[i]:
                ur = 0
            if ur:
                x = iv(ur)
                if a.minimum[i] > 1:
                    f = bv()
                    model.add(x >= a.minimum[i] * f)
                    model.add(x <= ur * f)
                    model.add_hint(f, int(R[b][i] > 0))
                model.add_hint(x, R[b][i])
            else:
                x = 0
            if ue:
                y = iv(ue)
                model.add_hint(y, X[b][i])
            else:
                y = 0
            rr.append(x)
            xx.append(y)
            regular_bounds.append(ur)
            express_bounds.append(ue)
            objective.append(weight * (a.r[i] * x + a.e[i] * y))
        regular[b] = rr
        express[b] = xx
        model.add(sum(a.w[i] * rr[i] for i in range(a.N)) <= capr)
        model.add(sum(a.w[i] * xx[i] for i in range(a.N)) <= cape)

        if sum(express_bounds):
            q = bv()
            amount = sum(xx)
            model.add(amount >= q)
            model.add(amount <= sum(express_bounds) * q)
            model.add_hint(q, int(any(X[b])))
            objective.append(weight * a.F * q)
        else:
            q = 0
        parent_use = used if b == root else used_at[(b - 1) // 2]
        if isinstance(parent_use, int) and isinstance(q, int):
            used_at[b] = parent_use + q
        else:
            cumulative = iv(a.Q)
            model.add(cumulative == parent_use + q)
            used_at[b] = cumulative

        for s, members in a.groups:
            ub = sum(regular_bounds[i] for i in members)
            if ub <= 0:
                continue
            sup = a.sup[s]
            count = sum(rr[i] for i in members)
            feeactive = bv()
            model.add(count >= feeactive)
            model.add(count <= ub * feeactive)
            hint_count = sum(R[b][i] for i in members)
            model.add_hint(feeactive, int(hint_count > 0))
            objective.append(weight * sup["fee"] * feeactive)
            theta = sup["threshold"]
            if theta <= 1:
                discounted = count
            elif theta > ub or not sup["rebate"]:
                discounted = 0
            else:
                discount = bv()
                model.add(count >= theta).only_enforce_if(discount)
                model.add(count <= theta - 1).only_enforce_if(discount.Not())
                model.add(discount <= feeactive)
                discounted = iv(ub)
                model.add(discounted == count).only_enforce_if(discount)
                model.add(discounted == 0).only_enforce_if(discount.Not())
                model.add_hint(discount, int(hint_count >= theta))
                model.add_hint(discounted, hint_count if hint_count >= theta else 0)
            objective.append(-weight * sup["rebate"] * discounted)

        state = inherited.pop(b)
        presale = []
        for i in range(a.N):
            l = a.lead[i]
            arrival = 0
            if t >= l:
                source = ((b + 1) >> l) - 1
                arrival = regular[source][i] if source in node_set else R[source][i]
            p = state[i]
            fresh = a.p[i] * (arrival + xx[i])
            presale.append(tuple(p[:-1]) + (p[-1] + fresh,))
        model.add(sum(a.v[i] * presale[i][-1] for i in range(a.N)) <= a.C)

        last = t + 1 == a.T
        for edge in (2 * b, 2 * b + 1):
            child = []
            for i in range(a.N):
                if i % 32 == 0 and time.monotonic() + 0.04 >= end:
                    return None
                d = a.D[edge][i]
                p = presale[i]
                ub = a.C // a.v[i]
                if last:
                    first = positive_part(p[0] - d, ub - d)
                    final = first if len(p) == 1 else positive_part(p[-1] - d, ub - d)
                else:
                    residual = [positive_part(x - d, ub - d) for x in p]
                    first, final = residual[0], residual[-1]
                    if len(p) == 1:
                        child.append((0,))
                    else:
                        aged = []
                        for x in residual[1:]:
                            if isinstance(x, int) and isinstance(first, int):
                                aged.append(x - first)
                            else:
                                z = iv(ub)
                                model.add(z == x - first)
                                aged.append(z)
                        aged.append(aged[-1])
                        child.append(tuple(aged))
                lost = d - p[-1] + final
                held = final - first
                cost = a.u[i] * lost + a.g[i] * first + a.h[i] * held
                if last:
                    cost += a.g[i] * held
                objective.append((weight >> 1) * cost)
            if not last:
                inherited[edge + 1] = child

    model.minimize(sum(objective))
    remaining = min(seconds, end - time.monotonic() - 0.12)
    if remaining < 0.05:
        return None
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = remaining
    solver.parameters.num_workers = 2
    solver.parameters.random_seed = 2026
    solver.parameters.log_search_progress = False
    status = solver.solve(model)
    if status not in (cp.OPTIMAL, cp.FEASIBLE):
        return None
    result = []
    for b in nodes:
        rr = [x if isinstance(x, int) else int(solver.value(x)) for x in regular[b]]
        xx = [x if isinstance(x, int) else int(solver.value(x)) for x in express[b]]
        result.append((b, rr, xx))
    return result, status == cp.OPTIMAL


def _search(a, start, deadline, incumbent, validation_time):
    rng = random.Random(20260517)
    best = incumbent
    reserve = max(0.45, 2.2 * validation_time + 0.18)
    end = deadline - reserve
    if time.monotonic() >= end or not a.B or not a.N:
        return best

    def consider(R, X):
        nonlocal best, reserve, end
        if time.monotonic() >= deadline - 0.08:
            return False
        before = time.monotonic()
        value = _validate(a, R, X, deadline - 0.035)
        measured = time.monotonic() - before
        reserve = max(reserve, 1.8 * measured + 0.15)
        end = deadline - reserve
        if value is not None and value < best["objective_value"]:
            best = _answer(_copy_matrix(R), _copy_matrix(X), value)
            return True
        return False

    cells = a.B * a.N
    age_cells = a.B * sum(a.H)
    initial_budget = max(0.0, end - time.monotonic())
    if cells >= 20000 or age_cells >= 100000:
        try:
            qend = min(end, time.monotonic() + max(0.2, 0.25 * initial_budget))
            R, X = _quick_policy(a, qend)
            consider(R, X)
        except Exception:
            pass
    if cells > 1000000 or age_cells > 3500000 or time.monotonic() >= end:
        return best

    R = _copy_matrix(best["regular"])
    X = _copy_matrix(best["express"])
    plan = None
    try:
        plan = _Plan(a, R, X, best["objective_value"], end)
        now = time.monotonic()
        build_end = min(end, now + max(0.3, 0.34 * (end - now)))
        plan.end = build_end
        if not any(any(row) for row in R):
            _regular_pass(plan, 0, a.T, 0.60, cells <= 1200)
        else:
            _regular_pass(plan, 0, a.T, 0.15, False)
        if a.Q:
            for j in range(min(a.T, a.Q)):
                if not _express_antichain(plan, 0, a.T, cells <= 800, 0.15):
                    break
        if plan.score < best["objective_value"]:
            consider(plan.R, plan.X)
    except _Stop:
        if plan is not None and plan.score < best["objective_value"]:
            try:
                consider(plan.R, plan.X)
            except Exception:
                pass
    except Exception:
        plan = None

    if time.monotonic() >= end:
        return best

    model_size = a.B * (sum(a.H) + 3 * a.N)
    exact_possible = model_size <= 12500 and a.N <= 65 and a.T <= 12
    if exact_possible:
        cp_fraction = 0.86 if model_size < 800 else 0.53
    elif a.N <= 32 and a.T >= 3 and cells < 80000:
        cp_fraction = 0.27
    else:
        cp_fraction = 0.0
    now = time.monotonic()
    heuristic_end = end - cp_fraction * max(0.0, end - now)

    try:
        if plan is None or plan.score != best["objective_value"]:
            plan = _Plan(a, _copy_matrix(best["regular"]), _copy_matrix(best["express"]),
                         best["objective_value"], heuristic_end)
        plan.end = heuristic_end
        for j in range(3):
            plan.check()
            changes = _express_pass(plan, 0, a.T, cells <= 10000)
            changes += _regular_pass(plan, 0, a.T, 0.0, cells <= 10000, j % 2 == 0)
            if plan.score < best["objective_value"]:
                consider(plan.R, plan.X)
            if not changes:
                break

        failures = 0
        iteration = 0
        last_save = time.monotonic()
        while time.monotonic() < heuristic_end:
            if a.T <= 1 or failures > max(24, min(250, 2 * a.B)):
                break
            max_h = min(a.T, 6 if a.N <= 10 else 4)
            height = rng.randint(min(2, max_h), max_h)
            if iteration % 9 == 0 and cells <= 3000:
                height = a.T
            depth = a.T - height
            root = (1 << depth) - 1 + rng.randrange(1 << depth)
            improved = _destroy_rebuild(plan, root, height, rng, iteration % 5)
            iteration += 1
            failures = 0 if improved else failures + 1
            if improved and time.monotonic() - last_save > 1.0:
                consider(plan.R, plan.X)
                last_save = time.monotonic()
    except _Stop:
        pass
    except Exception:
        if plan is not None:
            try:
                plan.rollback()
            except Exception:
                plan = None

    if plan is not None and plan.score < best["objective_value"]:
        try:
            consider(plan.R, plan.X)
        except Exception:
            pass

    if cp_fraction <= 0 or time.monotonic() + 0.6 >= end:
        return best

    try:
        from ortools.sat.python import cp_model as cp
    except Exception:
        return best

    try:
        if exact_possible and time.monotonic() + 0.3 < end:
            available = end - time.monotonic()
            allowance = available if model_size < 1000 else available * 0.65
            result = _cp_repair(a, best["regular"], best["express"],
                                0, end, allowance, cp)
            if result is not None:
                edits, optimal = result
                RR = _copy_matrix(best["regular"])
                XX = _copy_matrix(best["express"])
                for b, rr, xx in edits:
                    RR[b], XX[b] = rr, xx
                consider(RR, XX)
                if optimal:
                    return best
    except Exception:
        pass

    # Conditional antichain repairs. Validate batches independently; never
    # substitute the CP objective for the independently replayed total.
    if a.T >= 2 and time.monotonic() + 0.25 < end:
        try:
            heights = [h for h in (3, 2, 4, 5) if h < a.T and
                       ((1 << h) - 1) * (sum(a.H) + 3 * a.N) <= 6000]
            for height in heights:
                if time.monotonic() + 0.20 >= end:
                    break
                depth = a.T - height
                roots = list(_level_nodes(0, depth))
                rng.shuffle(roots)
                RR = _copy_matrix(best["regular"])
                XX = _copy_matrix(best["express"])
                dirty = 0
                for root in roots:
                    remain = end - time.monotonic()
                    if remain < 0.22:
                        break
                    budget = min(2.5, max(0.15, remain / max(3, min(15, len(roots)))))
                    result = _cp_repair(a, RR, XX, root, end, budget, cp)
                    if result is not None:
                        edits, _ = result
                        saved = [(b, RR[b], XX[b]) for b, _, _ in edits]
                        for b, rr, xx in edits:
                            RR[b], XX[b] = rr, xx
                        # A local solve may return a worse feasible incumbent.
                        # Compare the suffix using an exact boundary replay.
                        local_new = _suffix_value(a, RR, XX, root, end)
                        for b, rr, xx in saved:
                            RR[b], XX[b] = rr, xx
                        local_old = _suffix_value(a, RR, XX, root, end)
                        if local_new is not None and local_old is not None and local_new < local_old:
                            for b, rr, xx in edits:
                                RR[b], XX[b] = rr, xx
                            dirty += 1
                    if dirty >= 8:
                        consider(RR, XX)
                        dirty = 0
                if dirty:
                    consider(RR, XX)
        except Exception:
            try:
                if dirty:
                    consider(RR, XX)
            except Exception:
                pass
    return best

# EVOLVE-BLOCK-END


def _suffix_value(a, R, X, root, deadline):
    """Exact replay restricted to a suffix, including its inherited pipeline."""
    path = []
    b = root
    while b:
        b = (b - 1) // 2
        path.append(b)
    path.reverse()
    state = [_prefix(x) for x in a.initial]
    used = 0
    for j, b in enumerate(path):
        nxt = path[j + 1] if j + 1 < len(path) else root
        t = (b + 1).bit_length() - 1
        used += int(any(X[b]))
        for i in range(a.N):
            l = a.lead[i]
            due = R[((b + 1) >> l) - 1][i] if t >= l else 0
            fresh = (due + X[b][i]) * a.p[i]
            z = state[i]
            z = z[:-1] + (z[-1] + fresh,)
            state[i] = _age(z, a.D[nxt - 1][i])
    stack = [(root, state, used)]
    total = 0
    while stack:
        if time.monotonic() >= deadline:
            raise _Stop()
        b, opening, used = stack.pop()
        t = (b + 1).bit_length() - 1
        wt = 1 << (a.T - t)
        used += int(any(X[b]))
        if used > a.Q:
            return None
        total += wt * (_purchase(a, R[b], False) + _purchase(a, X[b], True))
        cold = 0
        pre = []
        for i in range(a.N):
            l = a.lead[i]
            due = R[((b + 1) >> l) - 1][i] if t >= l else 0
            fresh = (due + X[b][i]) * a.p[i]
            z = opening[i]
            z = z[:-1] + (z[-1] + fresh,)
            pre.append(z)
            cold += z[-1] * a.v[i]
        if cold > a.C:
            return None
        last = t + 1 == a.T
        for edge in (2 * b, 2 * b + 1):
            child = []
            for i, z in enumerate(pre):
                d = a.D[edge][i]
                total += (wt >> 1) * _edge_cost(a, i, z, d, last)
                if not last:
                    child.append(_age(z, d))
            if not last:
                stack.append((edge + 1, child, used))
    return total


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)
    fallback = {"regular": [], "express": [], "objective_value": 0}
    best = fallback
    try:
        a = _Data(instance)
        zero = [0] * a.N
        # Shared immutable zero rows keep the first feasible policy inexpensive.
        R0 = [zero] * a.B
        X0 = [zero] * a.B
        before = time.monotonic()
        value = _validate(a, R0, X0, deadline - 0.035)
        if value is None:
            return fallback
        fallback = _answer(R0, X0, value)
        best = fallback
        validation_time = time.monotonic() - before
    except Exception:
        return best

    try:
        if time.monotonic() + 2.0 * validation_time + 0.25 < deadline:
            candidate = _search(a, start, deadline, fallback, validation_time)
            if candidate["objective_value"] <= best["objective_value"]:
                best = candidate
    except Exception:
        pass

    # Every saved incumbent has already passed _validate. Recheck the final
    # decision matrices when there is room for one more complete traversal.
    try:
        if time.monotonic() + 1.35 * validation_time + 0.08 < deadline:
            verified = _validate(a, best["regular"], best["express"], deadline - 0.025)
            if verified is None:
                return fallback
            return _answer(best["regular"], best["express"], verified)
    except _Stop:
        return best
    except Exception:
        return fallback
    return best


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
