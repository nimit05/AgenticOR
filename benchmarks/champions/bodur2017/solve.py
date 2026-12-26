def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import math
import time
import numpy as np

try:
    import highspy
except Exception:
    highspy = None


class _Data:
    def __init__(self, instance):
        self.m = int(instance["num_facilities"])
        self.n = int(instance["num_customers"])
        self.k = int(instance["num_scenarios"])

        facilities = sorted(instance["facilities"], key=lambda r: r["id"])
        customers = sorted(instance["customers"], key=lambda r: r["id"])
        scenarios = sorted(instance["scenarios"], key=lambda r: r["id"])

        for records, count in (
            (facilities, self.m),
            (customers, self.n),
            (scenarios, self.k),
        ):
            if len(records) != count or any(
                int(r["id"]) != i for i, r in enumerate(records)
            ):
                raise ValueError("Invalid identifier set")

        self.u = np.asarray(
            [r["capacity"] for r in facilities], dtype=np.float64
        )
        self.f = np.asarray(
            [r["opening_cost"] for r in facilities], dtype=np.float64
        )
        self.c = np.asarray(instance["transportation_costs"], dtype=np.float64)
        self.d = np.asarray(
            [r["demands"] for r in scenarios], dtype=np.float64
        )
        self.p = np.asarray(
            [r["probability"] for r in scenarios], dtype=np.float64
        )

        if self.c.shape != (self.m, self.n):
            raise ValueError("Invalid transportation matrix")
        if self.d.shape != (self.k, self.n):
            raise ValueError("Invalid demand matrix")

        self.total = self.d.sum(axis=1)
        self.peak = float(self.total.max(initial=0.0))
        self.flat_cost = self.c.ravel()
        self.rows = np.arange(self.m, dtype=np.int32)
        self.all_open = np.ones(self.m, dtype=np.bool_)


def _capacity_ok(a, x):
    return (
        bool(np.any(x))
        and float(a.u[x].sum()) + 1.0e-8 >= a.peak
    )


def _make_plan(a, arcs, quantities):
    arcs = np.asarray(arcs, dtype=np.int64)
    quantities = np.asarray(quantities, dtype=np.float64)
    positive = quantities > 0.0
    if not np.all(positive):
        arcs = arcs[positive]
        quantities = quantities[positive]
    cost = float(np.sum(a.flat_cost[arcs] * quantities))
    return (arcs, quantities, cost)


def _valid_plan(a, x, s, plan):
    if plan is None:
        return False
    arcs, q, cost = plan
    if len(arcs) != len(q) or not math.isfinite(cost):
        return False
    if not np.all(np.isfinite(q)) or np.any(q < 0.0):
        return False
    if len(arcs):
        if int(arcs.min()) < 0 or int(arcs.max()) >= a.m * a.n:
            return False
        ii = arcs // a.n
        jj = arcs % a.n
        if not np.all(x[ii]):
            return False
        supplied = np.bincount(ii, weights=q, minlength=a.m)
        received = np.bincount(jj, weights=q, minlength=a.n)
    else:
        supplied = np.zeros(a.m)
        received = np.zeros(a.n)
    return (
        bool(np.all(supplied <= a.u * x + 2.0e-6))
        and bool(np.all(received + 2.0e-6 >= a.d[s]))
    )


def _objective(a, x, plans):
    return float(
        math.fsum(float(v) for v in a.f[x])
        + math.fsum(
            float(a.p[s]) * float(plans[s][2]) for s in range(a.k)
        )
    )


def _valid_policy(a, x, plans, deadline=None):
    if len(x) != a.m or len(plans) != a.k:
        return False
    if not np.all((x == 0) | (x == 1)):
        return False
    if not _capacity_ok(a, x):
        return False
    for s, plan in enumerate(plans):
        if deadline is not None and not (s % 128):
            if time.monotonic() >= deadline:
                return False
        if not _valid_plan(a, x, s, plan):
            return False
    return math.isfinite(_objective(a, x, plans))


class _Incumbent:
    def __init__(self, a, plans):
        self.a = a
        self.x = a.all_open.copy()
        self.plans = plans
        self.value = _objective(a, self.x, plans)

    def consider(self, x, plans, stop):
        if plans is None or not _capacity_ok(self.a, x):
            return False
        value = _objective(self.a, x, plans)
        if not math.isfinite(value) or value >= self.value - 1.0e-8:
            return False
        if not _valid_policy(self.a, x, plans, stop):
            return False
        self.x = x.copy()
        self.plans = plans
        self.value = value
        return True


# EVOLVE-BLOCK-START
def _interval(a, x, demand, remaining=None, order=None):
    if remaining is None:
        remaining = a.u * x
    if order is None:
        order = np.flatnonzero(x)

    supply = remaining.tolist()
    needs = demand.tolist()
    facilities = order.tolist() if isinstance(order, np.ndarray) else order

    arcs = []
    values = []
    h = 0
    j = 0
    while h < len(facilities) and j < a.n:
        i = facilities[h]
        if supply[i] <= 0.0:
            h += 1
            continue
        if needs[j] <= 0.0:
            j += 1
            continue
        q = min(supply[i], needs[j])
        arcs.append(i * a.n + j)
        values.append(q)
        supply[i] -= q
        needs[j] -= q
        if supply[i] <= 0.0:
            h += 1
        if needs[j] <= 0.0:
            j += 1
    return _make_plan(a, arcs, values)


def _fallback(a, deadline):
    order = np.flatnonzero(a.all_open)
    plans = []
    for s in range(a.k):
        if not (s % 256) and time.monotonic() >= deadline:
            break
        plans.append(_interval(a, a.all_open, a.d[s], a.u, order))
    return plans


def _arc_order(a, x, mode, limit, stop):
    if time.monotonic() >= stop:
        return None
    active = np.flatnonzero(x)
    if len(active) == 0:
        return None

    n = a.n
    if len(active) * n <= limit:
        if mode == 0:
            arcs = (active[:, None] * n + np.arange(n)).ravel()
            permutation = np.argsort(a.flat_cost[arcs], kind="stable")
            return arcs[permutation]
        costs = a.c[active]
        pref = np.argsort(costs, axis=0, kind="stable")
        if len(active) > 1:
            columns = np.arange(n)
            regret = (
                costs[pref[1], columns] - costs[pref[0], columns]
            )
            if mode == 2:
                regret *= np.maximum(1.0, a.d.mean(axis=0))
            js = np.argsort(-regret, kind="stable")
        else:
            js = np.arange(n)
        return (active[pref[:, js]].T * n + js[:, None]).ravel()

    # Large instances use a restricted list followed by a residual sweep.
    width = max(1, min(len(active), 20, limit // max(1, n)))
    pieces = []
    columns_per_block = max(1, 400000 // max(1, len(active)))
    for lo in range(0, n, columns_per_block):
        if time.monotonic() >= stop:
            return None
        hi = min(n, lo + columns_per_block)
        cc = a.c[active, lo:hi]
        if width < len(active):
            near = np.argpartition(cc, width - 1, axis=0)[:width]
        else:
            near = np.argsort(cc, axis=0, kind="stable")[:width]
        pieces.append(
            (active[near] * n + np.arange(lo, hi)[None, :]).ravel()
        )
    arcs = np.concatenate(pieces)
    return arcs[np.argsort(a.flat_cost[arcs], kind="stable")]


def _greedy_batch(a, x, ids, arcs, stop):
    b = len(ids)
    supply = np.broadcast_to(
        (a.u * x)[:, None], (a.m, b)
    ).copy()
    demand = a.d[ids].T.copy(order="C")
    arc_chunks = []
    scenario_chunks = []
    quantity_chunks = []

    # Each nonzero assignment exhausts at least one endpoint.
    for h, arc in enumerate(arcs):
        if not (h & 255) and time.monotonic() >= stop:
            return None
        i, j = divmod(int(arc), a.n)
        q = np.minimum(supply[i], demand[j])
        nz = np.flatnonzero(q > 0.0)
        if not len(nz):
            continue
        supply[i] -= q
        demand[j] -= q
        scenario_chunks.append(nz)
        arc_chunks.append(np.full(len(nz), arc, dtype=np.int64))
        quantity_chunks.append(q[nz])

    if scenario_chunks:
        ss = np.concatenate(scenario_chunks)
        aa = np.concatenate(arc_chunks)
        qq = np.concatenate(quantity_chunks)
        perm = np.argsort(ss, kind="stable")
        counts = np.bincount(ss, minlength=b)
        aa = aa[perm]
        qq = qq[perm]
    else:
        aa = np.empty(0, dtype=np.int64)
        qq = np.empty(0, dtype=np.float64)
        counts = np.zeros(b, dtype=np.int64)

    result = []
    pos = 0
    order = np.flatnonzero(x)
    for h in range(b):
        if not (h & 127) and time.monotonic() >= stop:
            return None
        end = pos + int(counts[h])
        ai = aa[pos:end]
        qi = qq[pos:end]
        pos = end
        if np.any(demand[:, h] > 1.0e-9):
            residual = _interval(
                a, x, demand[:, h], supply[:, h], order
            )
            ai = np.concatenate((ai, residual[0]))
            qi = np.concatenate((qi, residual[1]))
        result.append(_make_plan(a, ai, qi))
    return result


def _greedy(a, x, ids, mode, stop, base=None):
    if not _capacity_ok(a, x) or time.monotonic() >= stop:
        return None
    arc_limit = 100000 if a.m * a.n <= 100000 else 60000
    arcs = _arc_order(a, x, mode, arc_limit, stop)
    if arcs is None:
        return None

    batch = max(8, min(2048, 1500000 // max(1, a.m + a.n)))
    result = []
    for lo in range(0, len(ids), batch):
        if time.monotonic() >= stop:
            return None
        part = _greedy_batch(a, x, ids[lo:lo + batch], arcs, stop)
        if part is None:
            return None
        for h, plan in enumerate(part):
            if base is not None:
                old = base[lo + h]
                if old[2] <= plan[2]:
                    plan = old
            result.append(plan)
    return result


def _sample(a, size, seed):
    if size >= a.k:
        return np.arange(a.k, dtype=np.int64), a.p.copy()

    # Systematic sampling in demand-total order, weighted by probability.
    order = np.argsort(a.total, kind="stable")
    weights = a.p[order]
    mass = float(weights.sum())
    if mass <= 0.0:
        ids = order[np.linspace(0, a.k - 1, size, dtype=int)]
        return ids, np.zeros(len(ids))

    rng = np.random.default_rng(seed)
    points = (np.arange(size) + rng.random(size)) * (mass / size)
    cs = np.cumsum(weights)
    idx = np.minimum(np.searchsorted(cs, points, side="right"), a.k - 1)
    ids, counts = np.unique(order[idx], return_counts=True)
    return ids, counts.astype(np.float64) * (mass / size)


def _screen_closures(a, x, plans, ids, weights, stop, dual=None):
    active = np.flatnonzero(x)
    if len(active) < 2 or time.monotonic() >= stop:
        return []
    slack = float(a.u[x].sum()) - a.peak
    closable = x & (a.u <= slack + 1.0e-8) & (a.f > 0.0)
    if not np.any(closable):
        return []

    # Price the traffic actually assigned to a facility at the cost of
    # an alternative destination with spare capacity in that scenario.
    penalty = np.zeros(a.m)
    usage = np.zeros(a.m)
    if len(ids) > 48:
        positions = np.linspace(0, len(ids) - 1, 48, dtype=int)
        scale = float(weights.sum()) / max(
            1.0e-30, float(weights[positions].sum())
        )
    else:
        positions = np.arange(len(ids))
        scale = 1.0

    for h in positions:
        if time.monotonic() >= stop:
            return []
        plan = plans[int(h)]
        aa, qq = plan[0], plan[1]
        ii = aa // a.n
        jj = aa % a.n
        used = np.bincount(ii, weights=qq, minlength=a.m)
        w = float(weights[h]) * scale
        usage += w * used
        spare = x & (a.u - used > 1.0e-7)
        alternative = np.flatnonzero(spare)
        if len(alternative) < 2:
            alternative = active
        if len(alternative) * a.n > 2000000:
            continue

        cc = a.c[alternative]
        best = np.argmin(cc, axis=0)
        first = alternative[best]
        costs = cc[best, np.arange(a.n)]
        if len(alternative) > 1:
            second = np.partition(cc, 1, axis=0)[1]
        else:
            second = costs
        replacement = np.where(first[jj] == ii, second[jj], costs[jj])
        delta = np.maximum(0.0, replacement - a.flat_cost[aa])
        penalty += w * np.bincount(
            ii, weights=qq * delta, minlength=a.m
        )

    if dual is not None:
        penalty = 0.55 * penalty + 0.45 * np.maximum(0.0, dual) * a.u

    utilization = usage / np.maximum(a.u * max(float(weights.sum()), 1e-12), 1e-12)
    estimate = a.f - penalty - 0.06 * utilization * np.maximum(a.f, 0.0)
    candidates = np.flatnonzero(closable)
    return sorted(
        candidates.tolist(),
        key=lambda i: (-float(estimate[i]), float(utilization[i]), i),
    )


def _construction_search(a, incumbent, stop):
    ids = np.arange(a.k, dtype=np.int64)
    all_x = a.all_open.copy()

    for mode in (0, 1, 2):
        if time.monotonic() >= stop:
            return
        candidate = _greedy(
            a, all_x, ids, mode, stop, incumbent.plans
        )
        if candidate is None:
            return
        incumbent.consider(all_x, candidate, stop)

    # With LP recourse available, reserve opening decisions for the
    # sampled descent. Avoid optimizing against a distorted greedy
    # transportation objective before the exact search begins.
    if highspy is not None and a.m * a.n <= 70000:
        return

    # Retain the original greedy opening search as a solver-free fallback.
    sample, weights = _sample(a, min(32, a.k), 2017)
    for round_id in range(min(5, a.m)):
        if time.monotonic() >= stop:
            break
        x = incumbent.x.copy()
        base = [incumbent.plans[int(s)] for s in sample]
        ranking = _screen_closures(a, x, base, sample, weights, stop)
        if not ranking:
            break
        initial = float(
            np.sum(a.f[x])
            + np.dot(weights, [p[2] for p in base])
        )
        best_score = initial
        best_x = None
        for i in ranking[:8]:
            if time.monotonic() >= stop:
                break
            trial = x.copy()
            trial[i] = False
            if not _capacity_ok(a, trial):
                continue
            trial_plans = _greedy(a, trial, sample, 0, stop)
            if trial_plans is None:
                break
            other = _greedy(a, trial, sample, 1, stop, trial_plans)
            if other is not None:
                trial_plans = other
            score = float(
                np.sum(a.f[trial])
                + np.dot(weights, [p[2] for p in trial_plans])
            )
            if score < best_score - 1.0e-7:
                best_score = score
                best_x = trial

        if best_x is None or time.monotonic() >= stop:
            break
        result = _greedy(a, best_x, ids, 0, stop)
        if result is None:
            break
        improved = _greedy(a, best_x, ids, 1, stop, result)
        if improved is not None:
            result = improved
        if not incumbent.consider(best_x, result, stop):
            break


class _Transport:
    """Optional continuous transportation improvement for fixed openings."""

    def __init__(self, a, stop):
        self.a = a
        self.h = highspy.Highs()
        h = self.h
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 2)
        h.setOptionValue("random_seed", 2017)
        h.setOptionValue("parallel", "off")
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("simplex_strategy", 1)
        h.setOptionValue("presolve", "off")
        h.setOptionValue("primal_feasibility_tolerance", 1.0e-8)
        h.setOptionValue("dual_feasibility_tolerance", 1.0e-8)

        if time.monotonic() >= stop:
            raise TimeoutError()

        m, n = a.m, a.n
        inf = highspy.kHighsInf
        lower = np.concatenate((np.full(m, -inf), a.d[0]))
        upper = np.concatenate((a.u, a.d[0]))
        h.addRows(
            m + n, lower, upper, 0,
            np.zeros(m + n + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
        self.customer_rows = np.arange(m, m + n, dtype=np.int32)
        self.capacity_lower = np.full(m, -inf)
        self.current = None
        self.calls = 0
        self.elapsed = 0.0

        # Accumulate full-distribution information while solving the
        # all-open transportation problems for the first time.
        self.root_seen = np.zeros(a.k, dtype=np.bool_)
        self.root_penalty = np.zeros(a.m, dtype=np.float64)
        self.root_usage = np.zeros(a.m, dtype=np.float64)
        self.root_price = np.zeros(a.m, dtype=np.float64)
        self.root_mass = 0.0
        self.root_count = 0
        self.root_plans = [None] * a.k
        self.last_penalty = None

        # Keep the physical arc IDs separate from the LP column IDs.
        # The restricted graph grows monotonically as scenarios are solved.
        self.present = np.zeros(m * n, dtype=np.bool_)
        self.arc_ids = np.empty(0, dtype=np.int64)
        self.full = False
        self.expansions = 0

        if m * n <= 900 or min(m, n) <= 10:
            initial = np.arange(m * n, dtype=np.int64)
        else:
            # Connect each customer to nearby facilities and each facility
            # to nearby customers. Tight instances need more initial arcs.
            ratio = float(a.u.sum()) / max(a.peak, 1.0e-12)
            width = 14 if ratio < 1.15 else 8
            wc = min(m, width)
            wf = min(n, max(4, width // 2))
            near_i = np.argpartition(a.c, wc - 1, axis=0)[:wc]
            near_j = np.argpartition(a.c, wf - 1, axis=1)[:, :wf]
            initial = np.unique(np.concatenate((
                (near_i * n + np.arange(n)[None, :]).ravel(),
                (np.arange(m)[:, None] * n + near_j).ravel(),
            )))
        self._add_arcs(initial)

    def _add_arcs(self, arcs):
        arcs = np.asarray(arcs, dtype=np.int64)
        if not len(arcs):
            return
        arcs = arcs[~self.present[arcs]]
        if not len(arcs):
            return

        a = self.a
        count = len(arcs)
        indices = np.empty(2 * count, dtype=np.int32)
        indices[0::2] = arcs // a.n
        indices[1::2] = a.m + arcs % a.n
        starts = np.arange(0, 2 * count + 1, 2, dtype=np.int32)
        status = self.h.addCols(
            count,
            a.flat_cost[arcs],
            np.zeros(count),
            np.full(count, highspy.kHighsInf),
            2 * count,
            starts,
            indices,
            np.ones(2 * count),
        )
        if status == highspy.HighsStatus.kError:
            raise RuntimeError("Transportation column insertion failed")
        self.present[arcs] = True
        self.arc_ids = np.concatenate((self.arc_ids, arcs))
        self.full = len(self.arc_ids) == a.m * a.n

    def set_open(self, x):
        if self.current is None or not np.array_equal(x, self.current):
            self.h.changeRowsBounds(
                self.a.m,
                self.a.rows,
                self.capacity_lower,
                self.a.u * x,
            )
            self.current = x.copy()

    def run(self, x, s, stop, extract=True, dual=False):
        start = time.monotonic()
        left = stop - start
        if left <= 0.015:
            return None

        a = self.a
        self.set_open(x)
        demand = a.d[s]
        self.h.changeRowsBounds(
            a.n, self.customer_rows, demand, demand
        )
        sol = None
        rounds = 0
        while True:
            left = stop - time.monotonic()
            if left <= 0.012:
                return None
            self.h.setOptionValue(
                "time_limit",
                self.h.getRunTime() + max(0.001, min(0.75, left - 0.005))
            )
            self.h.run()
            status = self.h.getModelStatus()

            if status != highspy.HighsModelStatus.kOptimal:
                # Infeasibility of a restricted graph does not imply that
                # the original transportation problem is infeasible.
                if (
                    not self.full
                    and status == highspy.HighsModelStatus.kInfeasible
                    and time.monotonic() < stop - 0.025
                ):
                    self._add_arcs(np.flatnonzero(~self.present))
                    continue
                return None

            if self.full:
                sol = self.h.getSolution() if extract or dual else None
                break

            sol = self.h.getSolution()
            row_dual = np.asarray(sol.row_dual, dtype=np.float64)
            if len(row_dual) != a.m + a.n:
                return None

            # Closed facilities have no usable supply, so pricing their
            # outgoing arcs is unnecessary for a fixed opening policy.
            reduced = (
                a.c
                - row_dual[:a.m, None]
                - row_dual[None, a.m:]
            )
            violation = (
                (reduced < -1.0e-7)
                & (~self.present.reshape(a.m, a.n))
                & x[:, None]
            )
            missing = np.flatnonzero(violation)
            if not len(missing):
                break

            rounds += 1
            self.expansions += 1
            if rounds >= 5:
                # Bound the number of reoptimizations for unusual graphs.
                missing = np.flatnonzero(~self.present)
            self._add_arcs(missing)

        value = float(self.h.getObjectiveValue())
        if not math.isfinite(value):
            return None

        plan = None
        prices = None
        self.last_penalty = None
        if extract:
            q = np.asarray(sol.col_value, dtype=np.float64)
            if len(q) != len(self.arc_ids) or np.any(q < -1.0e-7):
                return None

            # A degenerate simplex basis can leave tiny positive flows
            # on zero-capacity rows. Never return those closed arcs.
            positive = np.flatnonzero(q > 0.0)
            if not np.all(x):
                good = x[self.arc_ids[positive] // a.n]
                if np.any(q[positive[~good]] > 1.0e-7):
                    return None
                positive = positive[good]

            plan = _make_plan(
                a, self.arc_ids[positive], q[positive]
            )
            if not _valid_plan(a, x, s, plan):
                return None

        collect_root = (
            extract and not self.root_seen[s] and bool(np.all(x))
        )
        if dual or collect_root:
            prices = np.maximum(
                0.0, -np.asarray(sol.row_dual[:a.m], dtype=np.float64)
            )

            # For a fixed facility-price vector, customer duals can
            # independently take their minimum adjusted shipping cost.
            # Removing the cheapest facility permits increasing that
            # customer dual to its second-best adjusted shipping cost.
            penalty = a.u * prices
            if np.count_nonzero(x) >= 2:
                adjusted = a.c + prices[:, None]
                if not np.all(x):
                    adjusted[~x, :] = np.inf
                owner = np.argmin(adjusted, axis=0)
                first = adjusted[owner, np.arange(a.n)]
                second = np.partition(adjusted, 1, axis=0)[1]
                extra = np.maximum(0.0, second - first)
                penalty = penalty + np.bincount(
                    owner, weights=a.d[s] * extra, minlength=a.m
                )

            self.last_penalty = penalty
            if collect_root:
                w = float(a.p[s])
                self.root_seen[s] = True
                self.root_count += 1
                self.root_mass += w
                self.root_penalty += w * penalty
                self.root_price += w * prices
                self.root_usage += w * np.bincount(
                    plan[0] // a.n, weights=plan[1], minlength=a.m
                )
                self.root_plans[s] = plan

        self.calls += 1
        self.elapsed += time.monotonic() - start
        return value, plan, prices

    def average_time(self):
        return self.elapsed / max(1, self.calls)


def _polish(a, lp, x, base, stop, allow_partial):
    if not _capacity_ok(a, x):
        return None

    if base is None:
        plans = [None] * a.k
    else:
        plans = list(base)
    order = np.argsort(-a.p, kind="stable")
    for s0 in order:
        s = int(s0)
        if time.monotonic() >= stop:
            return plans if allow_partial and base is not None else None
        result = lp.run(x, s, stop, extract=True)
        if result is None:
            if base is None:
                return None
            if time.monotonic() >= stop:
                return plans if allow_partial else None
            continue
        plan = result[1]
        if plans[s] is None or plan[2] < plans[s][2]:
            plans[s] = plan
    return plans


def _sample_lp(a, lp, x, ids, weights, stop, need_plans):
    cost = float(np.sum(a.f[x]))
    plans = []
    dual = np.zeros(a.m)
    for h, s0 in enumerate(ids):
        if time.monotonic() >= stop:
            return None
        result = lp.run(
            x, int(s0), stop, extract=need_plans, dual=need_plans
        )
        if result is None:
            return None
        cost += float(weights[h]) * result[0]
        if need_plans:
            plans.append(result[1])
            dual += float(weights[h]) * result[2]
    return cost, plans, dual


def _move_candidates(a, x, ranking, sample_plans, weights, stop):
    candidates = []
    active = np.flatnonzero(x)
    closed = np.flatnonzero(~x)
    slack = float(a.u[x].sum()) - a.peak
    seen = set()

    def add(close, reopen):
        key = (tuple(close), tuple(reopen))
        if key in seen:
            return
        seen.add(key)
        decrease = sum(float(a.u[i]) for i in close)
        increase = sum(float(a.u[i]) for i in reopen)
        if decrease > slack + increase + 1.0e-8:
            return
        if len(active) - len(close) + len(reopen) < 1:
            return
        trial = x.copy()
        if close:
            trial[list(close)] = False
        if reopen:
            trial[list(reopen)] = True
        if _capacity_ok(a, trial):
            candidates.append(trial)

    for i in ranking[:min(36, len(ranking))]:
        add((i,), ())

    if len(closed):
        # Estimate savings from allowing a closed facility to serve
        # customers currently receiving more expensive transportation.
        benefit = np.zeros(a.m)
        shortlist = closed
        if len(closed) > 48:
            shortlist = closed[np.argsort(a.f[closed], kind="stable")[:48]]
        for h, plan in enumerate(sample_plans):
            if time.monotonic() >= stop:
                return candidates
            aa, qq = plan[0], plan[1]
            current = a.flat_cost[aa]
            jj = aa % a.n
            if len(shortlist) * len(jj) > 500000:
                break
            gain = np.maximum(
                0.0, current[None, :] - a.c[shortlist[:, None], jj]
            )
            benefit[shortlist] += float(weights[h]) * np.sum(
                gain * qq[None, :], axis=1
            )
        reopen_order = sorted(
            shortlist.tolist(),
            key=lambda i: (float(a.f[i] - benefit[i]), i),
        )
        for i in reopen_order[:6]:
            add((), (i,))

        other = sorted(
            active.tolist(),
            key=lambda i: (-float(a.f[i]), i),
        )
        close_order = list(dict.fromkeys(ranking[:10] + other[:8]))
        for i in close_order[:12]:
            for j in reopen_order[:6]:
                add((i,), (j,))

    # A small collection of compound closures can remove redundant
    # facilities whose individual sampled improvements are marginal.
    for h, i in enumerate(ranking[:4]):
        for j in ranking[h + 1:5]:
            add((i, j), ())
    return candidates


def _joint_opening_mip(a, lp, incumbent, stop, seed, sample_size):
    """Optimize coordinated opening changes on a restricted scenario set.

    Only the binary policy is retained. Its shipments are subsequently
    optimized and checked against the full original distribution.
    """
    now = time.monotonic()
    if (
        highspy is None or a.m < 3 or a.k < 1
        or a.m * a.n > 20000
        or stop - now < 0.8
    ):
        return None

    slack = float(a.u.sum()) - a.peak
    eligible = (a.f > 0.0) & (a.u <= slack + 1.0e-8)
    if not np.any(eligible):
        return None

    # Full-distribution dual information is used for screening.
    # With incomplete root information, use it only for ranking.
    complete_root = lp.root_count == a.k
    mass = max(1.0e-12, lp.root_mass)
    total_mass = float(a.p.sum())
    scale = total_mass / mass
    penalty = lp.root_penalty * scale
    usage = lp.root_usage * scale
    prices = lp.root_price / mass

    possible = eligible.copy()
    if complete_root:
        possible &= (
            lp.root_penalty <= a.f + 1.0e-4
        )

    # Always allow reopening existing closed facilities.
    possible |= ~incumbent.x
    variable_ids = np.flatnonzero(possible)
    if not len(variable_ids):
        return None

    priority = (
        a.f - penalty
        - 0.10 * np.maximum(a.f, 0.0)
        * usage / np.maximum(a.u, 1.0e-10)
    )
    priority[~incumbent.x] += (
        2.0 * np.max(np.abs(a.f), initial=1.0)
    )

    # Restrict the integer dimension, not the original feasibility
    # test. Facilities outside this neighborhood remain open.
    if len(variable_ids) > 32:
        order = np.argsort(-priority[variable_ids], kind="stable")
        selected = variable_ids[order[:32]]
        possible[:] = False
        possible[selected] = True
        possible |= ~incumbent.x

    ids, weights = _sample(a, min(sample_size, a.k), seed)
    b = len(ids)
    if b == 0:
        return None

    m, n = a.m, a.n
    inf = highspy.kHighsInf

    # Build a sparse common transportation graph. Include the current
    # and all-open witnesses so the restricted graph has a known
    # feasible allocation for the sampled incumbent policy.
    graph = np.zeros((m, n), dtype=np.bool_)
    columns = np.arange(n)
    if m * n <= 900:
        graph[:] = True
    else:
        width = min(m, 9 if slack > 0.14 * a.peak else 13)
        nearest = np.argpartition(a.c, width - 1, axis=0)[:width]
        graph[nearest, columns[None, :]] = True

        width2 = min(m, 7)
        adjusted = a.c + prices[:, None]
        near_dual = np.argpartition(
            adjusted, width2 - 1, axis=0
        )[:width2]
        graph[near_dual, columns[None, :]] = True

        width3 = min(n, 5)
        near_customer = np.argpartition(
            a.c, width3 - 1, axis=1
        )[:, :width3]
        graph[np.arange(m)[:, None], near_customer] = True

        for s0 in ids:
            s = int(s0)
            graph.ravel()[incumbent.plans[s][0]] = True
            if lp.root_seen[s]:
                graph.ravel()[lp.root_plans[s][0]] = True

    arcs = np.flatnonzero(graph.ravel())
    na = len(arcs)
    if not na or b * na > 65000:
        return None

    ai = (arcs // n).astype(np.int32)
    aj = (arcs % n).astype(np.int32)
    row_count = 1 + b * (m + n)
    col_count = m + b * na

    if time.monotonic() >= stop - 0.45:
        return None

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 2)
    h.setOptionValue("parallel", "off")
    h.setOptionValue("random_seed", int(seed))
    h.setOptionValue("mip_rel_gap", 0.00025)
    h.setOptionValue("mip_max_nodes", 800)

    # Row zero is the original worst-case capacity constraint.
    # Each scenario has m linked capacity rows and n demand rows.
    row_lower = np.full(row_count, -inf)
    row_upper = np.zeros(row_count)
    row_lower[0] = a.peak
    row_upper[0] = inf
    offsets = 1 + np.arange(b, dtype=np.int32) * (m + n)
    demand_rows = offsets[:, None] + m + columns[None, :]
    row_lower[demand_rows] = a.d[ids]
    row_upper[demand_rows] = a.d[ids]

    status = h.addRows(
        row_count, row_lower, row_upper, 0,
        np.zeros(row_count + 1, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.float64),
    )
    if status == highspy.HighsStatus.kError:
        return None

    # Columns for opening decisions: one aggregate capacity
    # coefficient and one negative capacity coefficient per scenario.
    x_indices = np.empty((m, b + 1), dtype=np.int32)
    x_indices[:, 0] = 0
    x_indices[:, 1:] = (
        np.arange(m, dtype=np.int32)[:, None] + offsets[None, :]
    )
    x_values = np.empty((m, b + 1), dtype=np.float64)
    x_values[:, 0] = a.u
    x_values[:, 1:] = -a.u[:, None]

    # Each shipment column appears in exactly two rows.
    flow_indices = np.empty((b, na, 2), dtype=np.int32)
    flow_indices[:, :, 0] = offsets[:, None] + ai[None, :]
    flow_indices[:, :, 1] = offsets[:, None] + m + aj[None, :]

    indices = np.concatenate((
        x_indices.ravel(), flow_indices.ravel()
    ))
    values = np.concatenate((
        x_values.ravel(), np.ones(2 * b * na)
    ))
    starts = np.empty(col_count + 1, dtype=np.int32)
    starts[:m + 1] = np.arange(m + 1, dtype=np.int32) * (b + 1)
    starts[m:] = (
        m * (b + 1)
        + 2 * np.arange(b * na + 1, dtype=np.int32)
    )

    costs = np.concatenate((
        a.f,
        (weights[:, None] * a.flat_cost[arcs][None, :]).ravel()
    ))
    lower = np.zeros(col_count)
    upper = np.full(col_count, inf)
    upper[:m] = 1.0
    lower[:m] = (~possible).astype(np.float64)

    # These upper bounds follow from nonnegative shipments and
    # exact demand satisfaction in the candidate-generation model.
    upper[m:] = np.minimum(
        a.d[ids][:, aj], a.u[ai][None, :]
    ).ravel()

    status = h.addCols(
        col_count, costs, lower, upper, len(indices),
        starts, indices, values
    )
    if status == highspy.HighsStatus.kError:
        return None

    binary_ids = np.flatnonzero(possible).astype(np.int32)
    status = h.changeColsIntegrality(
        len(binary_ids), binary_ids,
        np.full(
            len(binary_ids), int(highspy.HighsVarType.kInteger),
            dtype=np.uint8
        )
    )
    if status == highspy.HighsStatus.kError:
        return None

    # Supply a complete feasible MIP start using the incumbent's
    # sampled transportation allocations.
    try:
        start_values = np.zeros(col_count)
        start_values[:m] = incumbent.x.astype(np.float64)
        arc_position = np.full(m * n, -1, dtype=np.int32)
        arc_position[arcs] = np.arange(na, dtype=np.int32)
        valid_start = True
        for h0, s0 in enumerate(ids):
            plan = incumbent.plans[int(s0)]
            pos = arc_position[plan[0]]
            if np.any(pos < 0):
                valid_start = False
                break
            np.add.at(
                start_values,
                m + h0 * na + pos,
                plan[1]
            )
        if valid_start:
            h.setSolution(
                col_count,
                np.arange(col_count, dtype=np.int32),
                start_values
            )
    except Exception:
        pass

    left = stop - time.monotonic()
    if left < 0.30:
        return None

    h.setOptionValue("time_limit", max(0.05, left - 0.18))
    h.run()
    if time.monotonic() >= stop:
        return None

    sol = h.getSolution()
    if not sol.value_valid:
        return None
    raw = np.asarray(sol.col_value[:m], dtype=np.float64)
    if (
        len(raw) != m or not np.all(np.isfinite(raw))
        or np.any(np.abs(raw - np.rint(raw)) > 1.0e-5)
    ):
        return None

    trial = np.rint(raw).astype(np.bool_)
    if not _capacity_ok(a, trial):
        return None
    if np.array_equal(trial, incumbent.x):
        return None
    return trial


def _evaluate_joint_policy(a, lp, incumbent, trial, stop):
    """Evaluate every scenario, reusing unaffected optimal witnesses."""
    if trial is None or not _capacity_ok(a, trial):
        return False

    removed = incumbent.x & ~trial
    reopened = trial & ~incumbent.x
    subset = not np.any(reopened)
    plans = [None] * a.k
    pending = []

    # Reuse is exact when a pure closure removes no used shipping arc.
    # With reopenings, optimize all scenarios to capture the benefit.
    for s in range(a.k):
        if not (s & 127) and time.monotonic() >= stop - 0.08:
            return False
        old = incumbent.plans[s]
        if subset and not np.any(removed[old[0] // a.n]):
            plans[s] = old
        else:
            pending.append(s)

    # Evaluate the largest probability-weighted demands first.
    pending.sort(key=lambda s: -float(a.p[s] * a.total[s]))
    for s in pending:
        if time.monotonic() >= stop - 0.08:
            return False
        result = lp.run(trial, s, stop - 0.04, extract=True)
        if result is None:
            return False
        plans[s] = result[1]

    return incumbent.consider(trial, plans, stop)


def _sampled_descent(a, lp, incumbent, stop, seed, size):
    """Construct a multi-closure policy before full scenario evaluation."""
    if a.m < 2 or time.monotonic() >= stop - 0.2:
        return

    ids, weights = _sample(a, min(a.k, size), seed)
    if not len(ids):
        return

    # Start from all open, independently of the greedy construction.
    # In particular, a poor greedy closure should not constrain this search.
    x = a.all_open.copy()
    slack = float(a.u.sum()) - a.peak
    eligible = (a.f > 0.0) & (a.u <= slack + 1.0e-8)
    if not np.any(eligible):
        return

    b = len(ids)
    plans = []
    traffic = np.zeros((b, a.m), dtype=np.float64)
    prices = np.zeros((b, a.m), dtype=np.float64)
    penalties = np.zeros((b, a.m), dtype=np.float64)

    for h, s0 in enumerate(ids):
        if time.monotonic() >= stop - 0.1:
            return
        result = lp.run(x, int(s0), stop, extract=True, dual=True)
        if result is None:
            return
        plan = result[1]
        plans.append(plan)
        traffic[h] = np.bincount(
            plan[0] // a.n, weights=plan[1], minlength=a.m
        )
        prices[h] = result[2]
        if lp.last_penalty is not None:
            penalties[h] = lp.last_penalty
        else:
            penalties[h] = a.u * prices[h]

    # Reserve enough time for the full scenario witness, including
    # extraction and incumbent validation.
    per_call = max(0.00006, lp.average_time())
    full_budget = a.k * (1.45 * per_call + 0.000045) + 0.25
    search_stop = stop - full_budget
    if time.monotonic() >= search_stop:
        return

    # Upper priorities on sampled net savings. Previously evaluated
    # closures are lazily repriced as the selected policy changes.
    upper = a.f.copy()
    if lp.root_count == a.k:
        # A full-distribution certificate takes precedence over
        # noisy apparent savings on the working sample.
        upper[lp.root_penalty > a.f + 1.0e-4] = -math.inf
    sampled_value = float(
        np.sum(a.f[x]) + np.dot(weights, [p[2] for p in plans])
    )
    champion = x.copy()
    champion_value = sampled_value
    accepted = 0
    score_floor = 1.0e-6

    for step in range(min(24, a.m - 1)):
        if time.monotonic() >= search_stop:
            break
        slack = float(a.u[x].sum()) - a.peak
        possible = (
            x & (a.f > 0.0)
            & (a.u <= slack + 1.0e-8)
        )
        if not np.any(possible):
            break

        # Include the price of replacing customers' cheapest
        # dual-adjusted supplier as well as the lost capacity value.
        dual_penalty = np.sum(
            weights[:, None] * penalties, axis=0
        )
        upper = np.minimum(upper, a.f - dual_penalty + 1.0e-5)
        possible &= upper > score_floor
        if not np.any(possible):
            break

        usage = np.sum(weights[:, None] * traffic, axis=0)
        rank = _screen_closures(
            a, x, plans, ids, weights, search_stop,
            np.sum(weights[:, None] * prices, axis=0)
        )
        position = np.full(a.m, a.m, dtype=np.float64)
        if rank:
            position[rank] = np.arange(len(rank))

        # Combine an optimistic saving with a throughput penalty and
        # the alternative-shipment estimate. The latter is a ranking
        # heuristic only, not a pruning bound.
        candidates = np.flatnonzero(possible)
        priority = (
            upper
            - 0.17 * np.maximum(a.f, 0.0)
            * usage / np.maximum(a.u, 1.0e-10)
            - 0.20 * np.maximum(a.f, 0.0)
            * position / max(1, len(rank))
        )
        candidates = candidates[
            np.argsort(-priority[candidates], kind="stable")
        ]

        best_gain = score_floor
        best_move = None
        tested = 0

        for i0 in candidates:
            if time.monotonic() >= search_stop:
                break
            i = int(i0)
            if upper[i] <= best_gain + 1.0e-7:
                continue

            trial = x.copy()
            trial[i] = False
            if not _capacity_ok(a, trial):
                continue

            affected = np.flatnonzero(traffic[:, i] > 0.0)
            if len(affected):
                # Try scenarios with the largest anticipated losses first.
                severity = weights[affected] * (
                    penalties[affected, i]
                    + 0.35 * traffic[affected, i]
                )
                affected = affected[
                    np.argsort(-severity, kind="stable")
                ]

            # The remaining scenarios contribute at least their dual
            # lower bounds. Replace each bound with its actual loss
            # as that scenario is optimized.
            bound = float(dual_penalty[i])
            loss = 0.0
            changes = []
            completed = True

            for h0 in affected:
                if time.monotonic() >= search_stop:
                    completed = False
                    break
                h = int(h0)
                result = lp.run(
                    trial, int(ids[h]), search_stop,
                    extract=True, dual=True
                )
                if result is None:
                    completed = False
                    break

                replacement = result[1]
                w = float(weights[h])
                loss += w * max(0.0, replacement[2] - plans[h][2])
                bound -= w * penalties[h, i]
                new_penalty = (
                    lp.last_penalty.copy()
                    if lp.last_penalty is not None
                    else a.u * result[2]
                )
                changes.append((h, replacement, result[2], new_penalty))

                optimistic = float(a.f[i]) - loss - max(0.0, bound)
                if optimistic <= best_gain + 1.0e-7:
                    upper[i] = min(upper[i], optimistic + 1.0e-5)
                    completed = False
                    break

            tested += 1
            if completed:
                gain = float(a.f[i]) - loss
                upper[i] = min(upper[i], gain + 1.0e-5)
                if gain > best_gain:
                    best_gain = gain
                    best_move = (i, trial, changes)

            # Prioritize taking a strong move over exhaustively
            # evaluating every marginally competitive candidate.
            if best_move is not None and tested >= 12:
                remaining_upper = upper[possible].max(initial=0.0)
                if best_gain >= 0.80 * remaining_upper or tested >= 22:
                    break

        if best_move is None:
            break

        i, x, changes = best_move
        for h, replacement, new_prices, new_penalty in changes:
            plans[h] = replacement
            traffic[h] = np.bincount(
                replacement[0] // a.n,
                weights=replacement[1],
                minlength=a.m,
            )
            prices[h] = new_prices
            penalties[h] = new_penalty

        # Unaffected plans are still optimal: their shipping decisions
        # remain feasible after removing an unused facility.
        traffic[:, i] = 0.0
        prices[:, i] = 0.0
        upper[i] = -math.inf
        accepted += 1
        sampled_value -= best_gain

        if sampled_value < champion_value - 1.0e-7:
            champion = x.copy()
            champion_value = sampled_value

    if not accepted or np.array_equal(champion, incumbent.x):
        return
    if not _capacity_ok(a, champion):
        return

    # Reuse sample witnesses when they belong to the selected policy.
    # Also reuse incumbent plans if this is a pure closure move and
    # none of the removed facilities shipped in the scenario.
    complete = [None] * a.k
    if np.array_equal(champion, x):
        for h, s0 in enumerate(ids):
            complete[int(s0)] = plans[h]

    subset = not np.any(champion & ~incumbent.x)
    removed = incumbent.x & ~champion
    order = np.argsort(-a.p, kind="stable")

    for s0 in order:
        s = int(s0)
        if complete[s] is not None:
            continue
        if time.monotonic() >= stop - 0.08:
            return

        if subset:
            old = incumbent.plans[s]
            if not np.any(removed[old[0] // a.n]):
                complete[s] = old
                continue

        result = lp.run(champion, s, stop - 0.05, extract=True)
        if result is None:
            return
        complete[s] = result[1]

    incumbent.consider(champion, complete, stop)


def _exact_closure_search(a, lp, incumbent, stop):
    """Explore promising closure combinations using exact recourse."""
    if a.m < 2 or a.k == 0 or time.monotonic() >= stop:
        return

    slack = float(a.u.sum()) - a.peak
    eligible = np.flatnonzero(
        (a.u <= slack + 1.0e-8) & (a.f > 0.0)
    )
    if not len(eligible):
        return

    per_call = max(0.00005, lp.average_time())
    full_time = a.k * (1.5 * per_call + 0.00014) + 0.15
    if stop - time.monotonic() < full_time + 0.25:
        return

    # Reuse individually optimized all-open scenario allocations.
    # Missing root witnesses are solved only if necessary.
    root_x = a.all_open.copy()
    if lp.root_count == a.k:
        root_plans = list(lp.root_plans)
    else:
        root_plans = list(lp.root_plans)
        for s in range(a.k):
            if root_plans[s] is not None:
                continue
            if time.monotonic() >= stop - 0.08:
                return
            result = lp.run(root_x, s, stop, extract=True)
            if result is None:
                return
            root_plans[s] = result[1]

    incumbent.consider(root_x, root_plans, stop)
    root_value = _objective(a, root_x, root_plans)

    if lp.root_count == a.k:
        eligible = eligible[
            lp.root_penalty[eligible] <= a.f[eligible] + 1.0e-4
        ]
        if not len(eligible):
            return

    if time.monotonic() >= stop:
        return

    # Record which facilities are actually used in each scenario.
    # Removing an unused facility leaves the old optimum feasible and
    # therefore optimal for the reduced transportation problem.
    if a.k * a.m > 5000000:
        return
    traffic = np.zeros((a.k, a.m), dtype=np.float64)
    for s, plan in enumerate(root_plans):
        if not (s & 127) and time.monotonic() >= stop:
            return
        traffic[s] = np.bincount(
            plan[0] // a.n, weights=plan[1], minlength=a.m
        )

    # Rank by optimistic net savings rather than throughput alone.
    # Low-throughput facilities can still be expensive to replace.
    expected = np.sum(traffic * a.p[:, None], axis=0)
    utilization = expected / np.maximum(a.u, 1.0e-12)
    priority = (
        a.f - lp.root_penalty
        - 0.09 * utilization * np.maximum(a.f, 0.0)
    )
    priority += np.where(
        incumbent.x, 0.0, 0.20 * np.maximum(a.f, 0.0)
    )
    order = eligible[np.argsort(-priority[eligible], kind="stable")]

    # Evaluate an additional closure relative to an exact parent policy.
    # Transportation losses are nonnegative scenario by scenario, so
    # exceeding the loss allowance permits safe early termination.
    def remove_one(parent_x, parent_plans, i, allowance, limit):
        if time.monotonic() >= limit:
            return None
        trial = parent_x.copy()
        trial[i] = False
        if not _capacity_ok(a, trial):
            return None

        if parent_plans is root_plans:
            used = traffic[:, i]
        else:
            used = np.zeros(a.k, dtype=np.float64)
            for s, plan in enumerate(parent_plans):
                if not (s & 127) and time.monotonic() >= limit:
                    return None
                aa, qq = plan[0], plan[1]
                mask = (aa >= i * a.n) & (aa < (i + 1) * a.n)
                if np.any(mask):
                    used[s] = float(np.sum(qq[mask]))

        affected = np.flatnonzero(used > 0.0)
        if len(affected):
            # Expensive and high-probability scenarios first so
            # unattractive closures can be discarded quickly.
            scores = a.p[affected] * used[affected]
            affected = affected[np.argsort(-scores, kind="stable")]

        plans = list(parent_plans)
        loss = 0.0
        for s0 in affected:
            if time.monotonic() >= limit:
                return None
            s = int(s0)
            result = lp.run(trial, s, limit, extract=True)
            if result is None:
                return None
            plan = result[1]
            difference = plan[2] - parent_plans[s][2]
            loss += float(a.p[s]) * difference
            plans[s] = plan
            if loss > allowance + 1.0e-5:
                return None

        return trial, plans, loss

    # A facility whose full all-open marginal penalty already exceeds
    # its fixed charge cannot become more attractive after other
    # capacities are removed. Keep only profitable singleton closures.
    promising = []
    singleton_cache = {}
    cache_limit = max(
        2, min(12, 2500000 // max(1, a.k * (a.m + a.n)))
    )

    # Leave a portion of this phase for combinations, rather than
    # spending the entire remaining budget on singleton screening.
    now = time.monotonic()
    singleton_stop = now + 0.62 * (stop - now)

    for i0 in order:
        if time.monotonic() >= singleton_stop:
            break
        i = int(i0)
        result = remove_one(
            root_x, root_plans, i, float(a.f[i]), singleton_stop
        )
        if result is None:
            continue

        trial, plans, loss = result
        saving = float(a.f[i]) - loss
        if saving <= 1.0e-7:
            continue

        promising.append((saving, i))
        incumbent.consider(trial, plans, stop)

        # Bound memory while retaining the most useful first branches.
        if len(singleton_cache) < cache_limit:
            singleton_cache[i] = (saving, trial, plans)
        else:
            worst = min(
                singleton_cache,
                key=lambda j: singleton_cache[j][0],
            )
            if saving > singleton_cache[worst][0]:
                del singleton_cache[worst]
                singleton_cache[i] = (saving, trial, plans)

    if len(promising) < 2 or time.monotonic() >= stop:
        return

    promising.sort(key=lambda z: (-z[0], z[1]))
    # Bound recursion depth and work on exceptionally loose instances.
    promising = promising[:24]
    count = len(promising)
    gains = np.asarray([z[0] for z in promising], dtype=np.float64)
    facilities = [z[1] for z in promising]
    suffix = np.zeros(count + 1, dtype=np.float64)
    suffix[:-1] = np.cumsum(gains[::-1])[::-1]

    # Taking every remaining independent saving is optimistic:
    # closures compete for the same replacement capacity.
    def optimistic_gain(first, spare):
        if first >= count:
            return 0.0
        if spare < -1.0e-8:
            return -math.inf

        # Fractional knapsack relaxation of remaining capacity removal.
        candidates = list(range(first, count))
        candidates.sort(
            key=lambda h: -float(gains[h])
            / max(1.0e-12, float(a.u[facilities[h]]))
        )
        bound = 0.0
        room = max(0.0, spare + 1.0e-8)
        for h in candidates:
            cap = float(a.u[facilities[h]])
            if cap <= room:
                bound += float(gains[h])
                room -= cap
            elif cap > 0.0:
                bound += float(gains[h]) * room / cap
                break
        return bound

    nodes = 0

    def explore(parent_x, parent_plans, parent_value, first, spare, depth):
        nonlocal nodes
        if (
            first >= count
            or depth >= 14
            or nodes >= 1800
            or time.monotonic() >= stop
        ):
            return
        if parent_value - suffix[first] >= incumbent.value + 1.0e-5:
            return
        if (
            parent_value - optimistic_gain(first, spare)
            >= incumbent.value + 1.0e-5
        ):
            return

        for h in range(first, count):
            if time.monotonic() >= stop or nodes >= 1800:
                return
            if parent_value - suffix[h] >= incumbent.value + 1.0e-5:
                break

            i = facilities[h]
            cap = float(a.u[i])
            if cap > spare + 1.0e-8:
                continue

            future = optimistic_gain(h + 1, spare - cap)
            if (
                parent_value - float(gains[h]) - future
                >= incumbent.value + 1.0e-5
            ):
                continue

            nodes += 1
            if depth == 0 and i in singleton_cache:
                saving, trial, plans = singleton_cache[i]
                value = root_value - saving
            else:
                # A closure with negative marginal savings cannot
                # improve any descendant relative to skipping it.
                # Also discard branches unable to beat the incumbent
                # even with all optimistic future savings.
                allowance = min(
                    float(a.f[i]),
                    incumbent.value - parent_value
                    + float(a.f[i]) + future + 1.0e-5,
                )
                if allowance < -1.0e-6:
                    continue
                result = remove_one(
                    parent_x, parent_plans, i, allowance, stop
                )
                if result is None:
                    continue
                trial, plans, loss = result
                value = parent_value - float(a.f[i]) + loss
                if value > parent_value + 1.0e-5:
                    continue

            if value < incumbent.value - 1.0e-8:
                incumbent.consider(trial, plans, stop)

            if value - future < incumbent.value + 1.0e-5:
                explore(
                    trial, plans, value, h + 1, spare - cap, depth + 1
                )

    explore(root_x, root_plans, root_value, 0, slack, 0)


def _lp_search(a, incumbent, stop):
    if highspy is None or a.m * a.n > 70000:
        return
    if stop - time.monotonic() < 0.5:
        return
    lp = _Transport(a, stop)
    if time.monotonic() >= stop:
        return

    # Retain every feasible greedy allocation unless replaced by a
    # verified, cheaper solution for exactly the same opening vector.
    initial_x = incumbent.x.copy()
    initial_stop = min(stop, time.monotonic() + 0.42 * (stop - time.monotonic()))
    polished = _polish(
        a, lp, initial_x, incumbent.plans, initial_stop, True
    )
    if polished is not None:
        incumbent.consider(initial_x, polished, stop)

    if lp.calls == 0 or time.monotonic() >= stop:
        return

    # Also evaluate the all-open policy after exact recourse improvement:
    # greedy closure decisions need not remain attractive after polishing.
    estimate = max(0.00005, lp.average_time()) * a.k
    if (
        not np.all(incumbent.x)
        and stop - time.monotonic() > 1.8 * estimate + 0.25
    ):
        complete = _polish(a, lp, a.all_open, None, stop, False)
        if complete is not None:
            incumbent.consider(a.all_open, complete, stop)

    # Construct a whole group of closures on a common sample before
    # spending the remaining budget on conventional local neighborhoods.
    slack = float(a.u.sum()) - a.peak
    closable = np.count_nonzero(
        (a.u <= slack + 1.0e-8) & (a.f > 0.0)
    )
    remaining = stop - time.monotonic()
    full_estimate = a.k * (
        1.45 * max(0.00006, lp.average_time()) + 0.000045
    ) + 0.25

    # Only rule out a facility using root penalties when every
    # original scenario has supplied a transportation certificate.
    promising_count = closable
    if lp.root_count == a.k:
        promising_count = int(np.count_nonzero(
            (a.u <= slack + 1.0e-8)
            & (a.f > 0.0)
            & (lp.root_penalty <= a.f + 1.0e-4)
        ))

    evaluated = {incumbent.x.tobytes()}

    # A stochastic restricted MIP can coordinate changes which are
    # unattractive individually. Reserve the cost of verifying its
    # solution before allocating any time to branch-and-bound.
    if (
        promising_count >= 2
        and remaining > 3.0 * full_estimate + 3.0
        and a.m * a.n <= 20000
    ):
        try:
            now = time.monotonic()
            mip_budget = min(
                8.0,
                0.19 * remaining,
                remaining - 2.5 * full_estimate - 1.0
            )
            if mip_budget >= 1.0:
                if a.m * a.n <= 900:
                    mip_size = min(a.k, 36)
                elif a.m * a.n <= 3000:
                    mip_size = min(a.k, 24)
                else:
                    mip_size = min(a.k, 14)

                joint = _joint_opening_mip(
                    a, lp, incumbent,
                    min(stop, now + mip_budget),
                    3097, mip_size
                )
                if (
                    joint is not None
                    and joint.tobytes() not in evaluated
                    and stop - time.monotonic() > full_estimate + 0.3
                ):
                    evaluated.add(joint.tobytes())
                    verify_stop = min(
                        stop - 0.25,
                        time.monotonic() + 1.35 * full_estimate + 0.3
                    )
                    _evaluate_joint_policy(
                        a, lp, incumbent, joint, verify_stop
                    )
        except Exception:
            pass

    remaining = stop - time.monotonic()
    full_estimate = a.k * (
        1.45 * max(0.00006, lp.average_time()) + 0.000045
    ) + 0.25

    if promising_count >= 2 and remaining > 1.65 * full_estimate + 0.6:
        # Use an independent, larger working sample for descent.
        # The stronger dual bounds reduce the number of moves that
        # require explicit recourse optimization.
        sample_size = int(np.clip(
            (remaining - full_estimate)
            / (165.0 * max(0.00006, lp.average_time())),
            32, 192
        ))
        descent_budget = min(
            0.73 * remaining,
            remaining - max(0.4, 0.85 * full_estimate)
        )
        if descent_budget > full_estimate + 0.3:
            try:
                _sampled_descent(
                    a, lp, incumbent,
                    min(stop, time.monotonic() + descent_budget),
                    8317, sample_size
                )
            except Exception:
                pass

    failed_rounds = 0
    evaluated.add(incumbent.x.tobytes())
    for round_id in range(min(30, a.m + 4)):
        now = time.monotonic()
        remaining = stop - now
        per_call = max(0.00005, lp.average_time())
        full_budget = 1.45 * per_call * a.k + 0.08
        if remaining < full_budget + 0.15:
            break

        sample_size = int(min(96, max(8, remaining / (100 * per_call))))
        if failed_rounds:
            sample_size = min(192, sample_size * 2)
        ids, weights = _sample(a, min(a.k, sample_size), 5719 + round_id)
        screening_stop = stop - full_budget
        x = incumbent.x.copy()
        baseline = _sample_lp(
            a, lp, x, ids, weights, screening_stop, True
        )
        if baseline is None:
            break

        ranking = _screen_closures(
            a, x, baseline[1], ids, weights, screening_stop, baseline[2]
        )
        moves = _move_candidates(
            a, x, ranking, baseline[1], weights, screening_stop
        )
        if not moves:
            break

        ranked = []
        for trial in moves:
            if time.monotonic() >= screening_stop:
                break
            key = trial.tobytes()
            if key in evaluated:
                continue
            threshold = max(0.5, 0.0003 * abs(baseline[0]))
            if not np.any(trial & ~x):
                # For pure closures, fixed charges decrease while optimal
                # shipping costs can only increase in each scenario.
                removed = x & ~trial
                delta = -float(np.sum(a.f[removed]))
                affected = []
                for h, plan in enumerate(baseline[1]):
                    mask = removed[plan[0] // a.n]
                    if np.any(mask):
                        severity = float(weights[h]) * float(
                            np.sum(plan[1][mask])
                        )
                        affected.append((severity, h))

                affected.sort(reverse=True)
                finished = True
                for _, h in affected:
                    if time.monotonic() >= screening_stop:
                        finished = False
                        break
                    result = lp.run(
                        trial, int(ids[h]), screening_stop,
                        extract=False, dual=False
                    )
                    if result is None:
                        finished = False
                        break
                    delta += float(weights[h]) * max(
                        0.0, result[0] - baseline[1][h][2]
                    )
                    if delta >= threshold:
                        finished = False
                        break
                if not finished:
                    continue
            else:
                # Reopenings and swaps may improve transportation even
                # in scenarios unaffected by the accompanying closure.
                result = _sample_lp(
                    a, lp, trial, ids, weights, screening_stop, False
                )
                if result is None:
                    break
                delta = result[0] - baseline[0]

            if delta < threshold:
                ranked.append((delta, key, trial))

        if not ranked:
            failed_rounds += 1
            if failed_rounds >= 2:
                break
            continue
        ranked.sort(key=lambda z: (z[0], z[1]))

        accepted = False
        for delta, key, trial in ranked[:3]:
            if stop - time.monotonic() < 1.1 * per_call * a.k + 0.05:
                break
            evaluated.add(key)
            trial_plans = _polish(a, lp, trial, None, stop, False)
            if trial_plans is None:
                break
            if incumbent.consider(trial, trial_plans, stop):
                accepted = True
                break
        if accepted:
            failed_rounds = 0
        else:
            failed_rounds += 1
            if failed_rounds >= 2:
                break

    # Revisit coordinated opening changes on an independent and
    # larger sample after ordinary local moves have stalled.
    remaining = stop - time.monotonic()
    per_call = max(0.00005, lp.average_time())
    full_estimate = a.k * (1.5 * per_call + 0.00014) + 0.15

    if (
        promising_count >= 2
        and remaining > 2.1 * full_estimate + 3.0
        and a.m * a.n <= 20000
    ):
        try:
            budget = min(
                10.0,
                0.38 * remaining,
                remaining - 1.8 * full_estimate - 0.6
            )
            if budget > 1.0:
                size = min(
                    a.k,
                    48 if a.m * a.n <= 900
                    else 32 if a.m * a.n <= 3000
                    else 20
                )
                joint = _joint_opening_mip(
                    a, lp, incumbent,
                    min(stop, time.monotonic() + budget),
                    17431, size
                )
                if (
                    joint is not None
                    and joint.tobytes() not in evaluated
                    and stop - time.monotonic() > full_estimate + 0.1
                ):
                    evaluated.add(joint.tobytes())
                    _evaluate_joint_policy(
                        a, lp, incumbent, joint,
                        min(
                            stop - 0.12,
                            time.monotonic() + 1.4 * full_estimate
                        )
                    )
        except Exception:
            pass

    # Search closure combinations against the full distribution after
    # the sampled local neighborhood has stopped improving.
    remaining = stop - time.monotonic()
    per_call = max(0.00005, lp.average_time())
    full_estimate = a.k * (1.5 * per_call + 0.00014) + 0.15

    if (
        a.m >= 2
        and a.m * a.n <= 20000
        and remaining > 1.4 * full_estimate + 0.5
    ):
        # Keep a short final polishing allowance. Every completed
        # improving policy is committed before exploring descendants.
        closure_stop = stop - min(
            0.18 * remaining, max(0.30, 0.45 * full_estimate)
        )
        try:
            _exact_closure_search(a, lp, incumbent, closure_stop)
        except Exception:
            # Preserve the verified local-search incumbent.
            pass

    # Retain the existing partial-polishing fallback for scenarios
    # not reached by an earlier optimization pass.
    if stop - time.monotonic() > 0.15:
        x = incumbent.x.copy()
        partial = _polish(a, lp, x, incumbent.plans, stop - 0.05, True)
        if partial is not None:
            incumbent.consider(x, partial, stop)


def _improve(a, incumbent, deadline, start, fallback_seconds):
    # The checker explicitly reads missing shipment entries as zero.
    # Reserve time in proportion to the number of positive shipments,
    # rather than to the full Cartesian product of all decisions.
    entries = a.k * (a.m + a.n)
    reserve = max(
        0.55,
        0.0000040 * entries,
        2.1 * fallback_seconds,
    )
    reserve = min(reserve, max(0.4, 0.40 * (deadline - start)))
    stop = deadline - reserve
    now = time.monotonic()
    if now >= stop:
        return

    if highspy is not None and a.m * a.n <= 70000:
        construction_stop = min(
            stop, now + max(0.35, min(5.0, 0.14 * (stop - now)))
        )
    else:
        construction_stop = stop

    try:
        _construction_search(a, incumbent, construction_stop)
    except Exception:
        pass

    if time.monotonic() < stop:
        try:
            _lp_search(a, incumbent, stop)
        except Exception:
            pass
# EVOLVE-BLOCK-END


def _reconstruct(a, x, plans, deadline):
    opened = np.flatnonzero(x).tolist()
    x_output = {str(i): int(x[i]) for i in range(a.m)}
    facility_keys = [str(i) for i in range(a.m)]
    customer_keys = [str(j) for j in range(a.n)]
    y = {}
    fixed = math.fsum(float(a.f[i]) for i in opened)
    shipping_parts = []

    for s, plan in enumerate(plans):
        if not (s % 128) and time.monotonic() >= deadline:
            # Complete the required witness even if upstream work used
            # more than its estimate. No further optimization is attempted.
            pass

        arcs, amounts, _ = plan
        scenario = {}
        cost = 0.0
        for arc, amount in zip(arcs.tolist(), amounts.tolist()):
            if amount <= 0.0:
                continue
            i, j = divmod(arc, a.n)
            ik = facility_keys[i]
            jk = customer_keys[j]
            row = scenario.get(ik)
            if row is None:
                row = {}
                scenario[ik] = row
            row[jk] = row.get(jk, 0.0) + amount
            cost += float(a.c[i, j]) * amount
        y[str(s)] = scenario
        shipping_parts.append(float(a.p[s]) * cost)

    return {
        "objective_value": float(fixed + math.fsum(shipping_parts)),
        "open_facilities": opened,
        "x": x_output,
        "y": y,
    }


def _validate_output(a, solution):
    xout = solution.get("x")
    yout = solution.get("y")
    opened = solution.get("open_facilities")

    if not isinstance(xout, dict) or len(xout) != a.m:
        return False
    if not isinstance(yout, dict) or len(yout) != a.k:
        return False
    if not isinstance(opened, list) or not opened:
        return False

    x = []
    for i in range(a.m):
        value = xout.get(str(i))
        if type(value) is not int or value not in (0, 1):
            return False
        x.append(value)
    if opened != [i for i in range(a.m) if x[i]]:
        return False

    fixed = math.fsum(float(a.f[i]) for i in opened)
    capacity = math.fsum(float(a.u[i]) for i in opened)
    if capacity + 2.0e-6 < a.peak:
        return False

    transport = []
    for s in range(a.k):
        scenario = yout.get(str(s))
        if not isinstance(scenario, dict):
            return False
        received = [0.0] * a.n
        scenario_cost = 0.0
        for key, row in scenario.items():
            i = int(key)
            if i < 0 or i >= a.m or key != str(i):
                return False
            if not isinstance(row, dict):
                return False
            used = 0.0
            cost_row = a.c[i]
            for customer_key, amount in row.items():
                j = int(customer_key)
                if j < 0 or j >= a.n or customer_key != str(j):
                    return False
                if type(amount) not in (int, float):
                    return False
                if not math.isfinite(amount) or amount < 0.0:
                    return False
                if not x[i] and amount != 0.0:
                    return False
                used += amount
                received[j] += amount
                scenario_cost += float(cost_row[j]) * amount
            if used > float(a.u[i]) * x[i] + 2.0e-6:
                return False

        if np.any(np.asarray(received) + 2.0e-6 < a.d[s]):
            return False
        transport.append(float(a.p[s]) * scenario_cost)

    objective = float(fixed + math.fsum(transport))
    if not math.isfinite(objective):
        return False
    solution["objective_value"] = objective
    return True


def _emergency_output(a):
    # Direct sparse two-pointer construction, independent of the search
    # representation and its optional transportation solver.
    keys = [str(i) for i in range(a.m)]
    jkeys = [str(j) for j in range(a.n)]
    result = {
        "objective_value": 0.0,
        "open_facilities": list(range(a.m)),
        "x": {key: 1 for key in keys},
        "y": {},
    }
    opening = math.fsum(a.f.tolist())
    transport = []
    for s in range(a.k):
        residual = a.u.tolist()
        i = 0
        scenario = {}
        cost = 0.0
        for j, request in enumerate(a.d[s].tolist()):
            while request > 0.0 and i < a.m:
                if residual[i] <= 0.0:
                    i += 1
                    continue
                q = min(request, residual[i])
                row = scenario.setdefault(keys[i], {})
                row[jkeys[j]] = q
                cost += float(a.c[i, j]) * q
                request -= q
                residual[i] -= q
        result["y"][str(s)] = scenario
        transport.append(float(a.p[s]) * cost)
    result["objective_value"] = float(opening + math.fsum(transport))
    return result


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)

    a = None
    fallback = None
    incumbent = None
    emergency = {
        "objective_value": 0.0,
        "open_facilities": [],
        "x": {},
        "y": {},
    }

    try:
        a = _Data(instance)
    except Exception:
        return emergency

    try:
        if not _capacity_ok(a, a.all_open):
            result = _emergency_output(a)
            _validate_output(a, result)
            return result

        construction_start = time.monotonic()
        fallback = _fallback(a, deadline)
        if len(fallback) != a.k:
            result = _emergency_output(a)
            _validate_output(a, result)
            return result

        fallback_seconds = time.monotonic() - construction_start
        incumbent = _Incumbent(a, fallback)

        if time.monotonic() < deadline:
            try:
                _improve(a, incumbent, deadline, start, fallback_seconds)
            except Exception:
                pass

        try:
            result = _reconstruct(a, incumbent.x, incumbent.plans, deadline)
            if _validate_output(a, result):
                return result
        except Exception:
            pass

        try:
            result = _reconstruct(a, a.all_open, fallback, deadline)
            if _validate_output(a, result):
                return result
        except Exception:
            pass

    except Exception:
        pass

    try:
        result = _emergency_output(a)
        if _validate_output(a, result):
            return result
        return result
    except Exception:
        return emergency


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
