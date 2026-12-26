def separate(instance, point, round_index):
    """Default A4 hook: no cuts. An admitted strengthening module, appended after the solver, replaces it."""
    return []

import time
import math
from collections import deque
from decimal import Decimal
from fractions import Fraction


def _rational(value):
    if isinstance(value, int):
        return Fraction(value)
    return Fraction(Decimal(str(value)))


class _Problem:
    def __init__(self, instance, deadline):
        self.deadline = deadline
        self.m = int(instance["dimensions"]["num_rows"])
        self.n = int(instance["dimensions"]["num_cols"])
        self.cost = instance["cost_vector"][:self.n]
        self.raw_columns = instance["constraint_matrix_A"]["columns"]
        self.columns = []
        self.nnz = 0
        self.bases = []
        self.best = None
        self.best_cost = None
        self.proved = False

        bc = instance.get("base_constraints")
        if instance.get("has_base_constraints", False) and bc is not None:
            rows = bc["D_matrix"]["rows"]
            lower = bc["lower_bounds_d1"]
            upper = bc["upper_bounds_d2"]
            for b, row in enumerate(rows):
                if time.monotonic() >= deadline:
                    raise TimeoutError
                self.bases.append(
                    (row, _rational(lower[b]), _rational(upper[b]))
                )

        for j in range(self.n):
            if j % 2048 == 0 and time.monotonic() >= deadline:
                raise TimeoutError
            raw = self.raw_columns[j] if j < len(self.raw_columns) else ()
            col = tuple(sorted({i for i in raw if 0 <= i < self.m}))
            self.columns.append(col)
            self.nnz += len(col)

    def validate(self, selected):
        """Check original-index decisions independently of the reduced model."""
        if not selected and self.n:
            return False
        seen = set()
        covered = bytearray(self.m)
        count = 0

        for j in selected:
            if type(j) is not int or j < 0 or j >= self.n or j in seen:
                return False
            seen.add(j)
            for i in self.columns[j]:
                if covered[i]:
                    return False
                covered[i] = 1
                count += 1

        if count != self.m:
            return False

        for row, lower, upper in self.bases:
            # Fast rejection followed by exact decimal-rational validation.
            total = math.fsum(float(row[j]) for j in selected)
            margin = 1e-10 * max(1.0, abs(total), abs(float(lower)),
                                 abs(float(upper)))
            if total < float(lower) - margin or total > float(upper) + margin:
                return False
            exact = sum(
                (_rational(row[j]) for j in selected if row[j]),
                Fraction(0),
            )
            if exact < lower or exact > upper:
                return False

        return True

    def consider(self, selected):
        """Only independently validated original solutions become incumbents."""
        try:
            chosen = sorted(int(j) for j in selected)
            value = sum(self.cost[j] for j in chosen)
            if self.best_cost is not None and value >= self.best_cost:
                return False
            if not self.validate(chosen):
                return False
            self.best = chosen
            self.best_cost = value
            return True
        except Exception:
            return False

    def output(self):
        chosen = self.best if self.best is not None else []
        selected = list(chosen)
        flags = bytearray(self.n)
        for j in selected:
            flags[j] = 1
        values = {str(j): float(flags[j]) for j in range(self.n)}
        objective = float(sum(self.cost[j] for j in selected))
        return {
            "objective_value": objective,
            "selected_rotations": selected,
            "variable_values": values,
        }


class _Residual:
    def __init__(self):
        self.fixed = []
        self.ids = []
        self.rows = []
        self.row_ids = []
        self.base_rows = []
        self.scaled_bases = []
        self.safe_scaling = True
        self.nnz = 0
        self.base_nnz = 0
        self.contradiction = False


def _empty_output(n):
    return {
        "objective_value": 0.0,
        "selected_rotations": [],
        "variable_values": {str(j): 0.0 for j in range(n)},
    }


# EVOLVE-BLOCK-START
def _early_construction(p, stop):
    """Try inexpensive disjoint packings before constructing a native model."""
    if time.monotonic() >= stop:
        return

    m, n = p.m, p.n
    cols, cost = p.columns, p.cost
    negatives = [
        j for j in range(n) if not cols[j] and cost[j] < 0
    ]

    if m == 0:
        p.consider(negatives)
        if not negatives and n:
            p.consider([min(range(n), key=cost.__getitem__)])
        if not p.bases and p.best is not None:
            p.proved = True
        return

    def attempt(order):
        used = bytearray(m)
        chosen = []
        left = m
        for k, j in enumerate(order):
            if k % 1024 == 0 and time.monotonic() >= stop:
                return
            col = cols[j]
            if not col or len(col) > left:
                continue
            if any(used[i] for i in col):
                continue
            for i in col:
                used[i] = 1
            chosen.append(j)
            left -= len(col)
            if left == 0:
                p.consider(chosen + negatives)
                if p.bases and negatives:
                    p.consider(chosen)
                return

    # Input order can preserve a useful constructed partition.
    attempt(range(n))
    if time.monotonic() < stop:
        attempt(range(n - 1, -1, -1))

    if n <= 150000 and time.monotonic() < stop:
        order = sorted(
            (j for j in range(n) if cols[j]),
            key=lambda j: (cost[j] / len(cols[j]), -len(cols[j]), j),
        )
        attempt(order)


def _reduce(p, stop):
    """Dominance by identical columns and queue-based singleton propagation."""
    r = _Residual()
    m, n = p.m, p.n
    cols, cost = p.columns, p.cost
    bases = p.bases
    representative = {}
    empty = []

    for j, col in enumerate(cols):
        if j % 1024 == 0 and time.monotonic() >= stop:
            raise TimeoutError

        if not col:
            if bases:
                empty.append(j)
            elif cost[j] < 0:
                r.fixed.append(j)
            continue

        if bases:
            key = (col, tuple(row[j] for row, _, _ in bases))
        else:
            key = col
        old = representative.get(key)
        if old is None or cost[j] < cost[old]:
            representative[key] = j

    if not m and not bases and not r.fixed and n:
        r.fixed.append(min(range(n), key=cost.__getitem__))

    incidence = [[] for _ in range(m)]
    active = bytearray(n)
    for k, j in enumerate(representative.values()):
        if k % 2048 == 0 and time.monotonic() >= stop:
            raise TimeoutError
        active[j] = 1
        for i in cols[j]:
            incidence[i].append(j)
    del representative

    degree = [len(row) for row in incidence]
    pending = deque(i for i, d in enumerate(degree) if d <= 1)
    covered = bytearray(m)
    work = 0

    while pending:
        if time.monotonic() >= stop:
            raise TimeoutError
        i = pending.popleft()
        if covered[i]:
            continue
        if degree[i] == 0:
            r.contradiction = True
            return r
        if degree[i] != 1:
            continue
        j = next((a for a in incidence[i] if active[a]), -1)
        if j < 0:
            r.contradiction = True
            return r

        r.fixed.append(j)
        for h in cols[j]:
            if covered[h]:
                r.contradiction = True
                return r
            covered[h] = 1

        # Each removed column is processed only once over the entire queue.
        for h in cols[j]:
            for a in incidence[h]:
                if not active[a]:
                    continue
                active[a] = 0
                for q in cols[a]:
                    if not covered[q]:
                        degree[q] -= 1
                        if degree[q] <= 1:
                            pending.append(q)
                work += 1
                if work % 2048 == 0 and time.monotonic() >= stop:
                    raise TimeoutError

    r.ids = [j for j in range(n) if active[j]]
    r.ids.extend(empty)
    local = [-1] * n
    for k, j in enumerate(r.ids):
        local[j] = k

    for i in range(m):
        if i % 1024 == 0 and time.monotonic() >= stop:
            raise TimeoutError
        if not covered[i]:
            row = [local[j] for j in incidence[i] if active[j]]
            if not row:
                r.contradiction = True
                return r
            r.rows.append(row)
            r.row_ids.append(i)
            r.nnz += len(row)

    del incidence, active, local

    # Save an immediately determined partition before processing base rows.
    if not r.rows:
        cheap_empty = [j for j in r.ids if cost[j] < 0]
        p.consider(r.fixed + cheap_empty)
        if bases and cheap_empty:
            p.consider(r.fixed)

    # For every base, subtract the exact contribution of forced rotations.
    # Accumulate sparse integer coefficients using a common decimal scale.
    for row, lower, upper in bases:
        if time.monotonic() >= stop:
            raise TimeoutError

        fixed_load = Fraction(0)
        for k, j in enumerate(r.fixed):
            if k % 2048 == 0 and time.monotonic() >= stop:
                raise TimeoutError
            if row[j]:
                fixed_load += _rational(row[j])

        lo = lower - fixed_load
        hi = upper - fixed_load
        if hi < 0:
            r.contradiction = True
            return r

        indices = []
        weights = []
        max_places = 0
        decimals = []

        for k, j in enumerate(r.ids):
            if k % 2048 == 0 and time.monotonic() >= stop:
                raise TimeoutError
            value = row[j]
            if not value:
                continue
            indices.append(k)
            weights.append(float(value))
            if r.safe_scaling:
                dec = Decimal(str(value))
                decimals.append(dec)
                max_places = max(max_places, -dec.as_tuple().exponent)
                if max_places > 100:
                    r.safe_scaling = False
                    decimals.clear()

        if not indices:
            if lo > 0:
                r.contradiction = True
                return r
            continue

        r.base_rows.append((indices, weights, float(lo), float(hi)))
        r.base_nnz += len(indices)

        if not r.safe_scaling:
            continue

        scale = 10 ** max_places
        coeff = []
        divisor = 0
        for k, dec in enumerate(decimals):
            if k % 2048 == 0 and time.monotonic() >= stop:
                raise TimeoutError
            numerator, denominator = dec.as_integer_ratio()
            a = numerator * (scale // denominator)
            coeff.append(a)
            divisor = math.gcd(divisor, abs(a))

        divisor = max(1, divisor)
        if divisor != 1:
            coeff = [a // divisor for a in coeff]

        # The left-hand side is integral after division. Directed rounding
        # of the bounds is exact even when the bounds have more decimals.
        low = math.ceil(lo * scale / divisor)
        high = math.floor(hi * scale / divisor)
        total = sum(coeff)

        low = max(0, low)
        high = min(total, high)
        if low > high:
            r.contradiction = True
            return r

        if total > (1 << 60) or any(a < 0 for a in coeff):
            r.safe_scaling = False
            r.scaled_bases.clear()
            continue

        if low > 0 or high < total:
            r.scaled_bases.append((indices, coeff, low, high))

    return r


def _greedy_residual(p, r, stop):
    """Scarce-row-first construction using sparse conflict updates."""
    if not r.rows or time.monotonic() >= stop:
        return
    size = len(r.ids)
    if size > 500000 or r.nnz > 6000000:
        return

    incidence = [[] for _ in range(size)]
    for i, row in enumerate(r.rows):
        if i % 1024 == 0 and time.monotonic() >= stop:
            return
        for k in row:
            incidence[k].append(i)

    counts = [len(row) for row in r.rows]
    order = sorted(range(len(r.rows)), key=counts.__getitem__)
    cost = [p.cost[j] for j in r.ids]
    empty_negative = [
        r.ids[k] for k in range(size) if not incidence[k] and cost[k] < 0
    ]

    for variant in range(3):
        if time.monotonic() >= stop:
            break
        blocked = bytearray(size)
        done = bytearray(len(r.rows))
        remaining = counts.copy()
        forced = deque()
        chosen = []
        pos = 0
        failed = False
        checks = 0

        while pos < len(order) or forced:
            if time.monotonic() >= stop:
                return
            if forced:
                i = forced.popleft()
            else:
                i = order[pos]
                pos += 1
            if done[i]:
                continue
            if remaining[i] == 0:
                failed = True
                break

            best_key = None
            pick = -1
            for k in r.rows[i]:
                if blocked[k]:
                    continue
                checks += 1
                if checks % 2048 == 0 and time.monotonic() >= stop:
                    return
                legs = incidence[k]
                length = len(legs)
                if remaining[i] == 1:
                    pick = k
                    break
                collateral = sum(remaining[h] - 1 for h in legs)
                if variant == 0:
                    key = (collateral / length, cost[k] / length, k)
                elif variant == 1:
                    key = (cost[k] / length, collateral / length, k)
                else:
                    key = (-length, collateral, cost[k], k)
                if best_key is None or key < best_key:
                    best_key, pick = key, k

            if pick < 0:
                failed = True
                break
            chosen.append(r.ids[pick])
            for h in incidence[pick]:
                done[h] = 1
            for h in incidence[pick]:
                for k in r.rows[h]:
                    if blocked[k]:
                        continue
                    blocked[k] = 1
                    for q in incidence[k]:
                        if not done[q]:
                            remaining[q] -= 1
                            if remaining[q] == 1:
                                forced.append(q)
                            elif remaining[q] == 0:
                                failed = True
                    if failed:
                        break
                if failed:
                    break
            if failed:
                break

        if not failed:
            p.consider(r.fixed + chosen + empty_negative)
            if p.bases and empty_negative:
                p.consider(r.fixed + chosen)
            if p.best is not None:
                return


def _bitset_search(p, r, stop):
    """Bounded Algorithm X search with MRV and exact base pruning."""
    nr, nc = len(r.rows), len(r.ids)
    if not nr or not nc or time.monotonic() >= stop:
        return
    # Python bitsets are dense in their highest occupied bit.
    if nr > 8000 or nc > 40000 or nr * nc > 40000000:
        return
    if r.nnz > 600000 or r.base_nnz > 150000:
        return

    row_masks = []
    col_masks = [0] * nc
    for i, row in enumerate(r.rows):
        if i % 128 == 0 and time.monotonic() >= stop:
            return
        mask = 0
        bit = 1 << i
        for k in row:
            mask |= 1 << k
            col_masks[k] |= bit
        row_masks.append(mask)

    base_data = r.scaled_bases if r.safe_scaling else []
    if len(base_data) > 32:
        base_data = []

    by_col = [[] for _ in range(nc)]
    upper = []
    lower = []
    initial_possible = []
    for b, (indices, coeff, lo, hi) in enumerate(base_data):
        upper.append(hi)
        lower.append(lo)
        initial_possible.append(sum(coeff))
        for k, a in zip(indices, coeff):
            by_col[k].append((b, a))

    base_count = len(base_data)
    costs = [p.cost[j] for j in r.ids]
    row_order = sorted(range(nr), key=lambda i: len(r.rows[i]))
    empty = [k for k in range(nc) if col_masks[k] == 0]
    negative_empty = [r.ids[k] for k in empty if costs[k] < 0]
    path = []
    nodes = 0
    found = False
    conflicts = {}
    cache_cap = min(12000, max(64, 24000000 // (nc // 8 + 64)))

    def conflict(k):
        cached = conflicts.get(k)
        if cached is not None:
            return cached
        legs = col_masks[k]
        out = 0
        while legs:
            bit = legs & -legs
            legs -= bit
            out |= row_masks[bit.bit_length() - 1]
        if len(conflicts) < cache_cap:
            conflicts[k] = out
        return out

    def visit(uncovered, available, loads, possible, depth):
        nonlocal nodes, found
        nodes += 1
        if found or depth >= 700 or time.monotonic() >= stop:
            return

        if not uncovered:
            candidate = r.fixed + [r.ids[k] for k in path]
            if p.consider(candidate + negative_empty):
                found = True
            elif negative_empty and p.consider(candidate):
                found = True
            return

        domain = 0
        minimum = nc + 1
        for pos, i in enumerate(row_order):
            if pos % 512 == 0 and time.monotonic() >= stop:
                return
            if not ((uncovered >> i) & 1):
                continue
            options = row_masks[i] & available
            count = options.bit_count()
            if count == 0:
                return
            if count < minimum:
                minimum = count
                domain = options
                if count == 1:
                    break

        if not domain:
            return

        choices = []
        while domain:
            bit = domain & -domain
            domain -= bit
            k = bit.bit_length() - 1

            if any(loads[b] + a > upper[b] for b, a in by_col[k]):
                continue

            eliminated = (conflict(k) & available).bit_count()
            length = col_masks[k].bit_count()
            benefit = 0.0
            for b, a in by_col[k]:
                deficit = lower[b] - loads[b]
                if deficit > 0:
                    benefit += min(1.0, a / deficit)

            score = (
                costs[k] / length
                + 0.12 * eliminated / length
                - 0.5 * benefit
            )
            choices.append((score, eliminated, k))
            if len(choices) % 128 == 0 and time.monotonic() >= stop:
                return

        choices.sort()
        for _, _, k in choices:
            if found or time.monotonic() >= stop:
                return
            removed = conflict(k) & available
            next_loads = loads
            next_possible = possible
            if base_count:
                next_loads = loads.copy()
                next_possible = possible.copy()
                for b, a in by_col[k]:
                    next_loads[b] += a
                lost = removed
                steps = 0
                while lost:
                    bit = lost & -lost
                    lost -= bit
                    for b, a in by_col[bit.bit_length() - 1]:
                        next_possible[b] -= a
                    steps += 1
                    if steps % 512 == 0 and time.monotonic() >= stop:
                        return
                if any(
                    next_loads[b] + next_possible[b] < lower[b]
                    for b in range(base_count)
                ):
                    continue

            path.append(k)
            visit(
                uncovered ^ col_masks[k],
                available ^ removed,
                next_loads,
                next_possible,
                depth + 1,
            )
            path.pop()

    visit(
        (1 << nr) - 1,
        (1 << nc) - 1,
        [0] * base_count,
        initial_possible,
        0,
    )


def _cp_sat(p, r, stop):
    """Native exact-one feasibility followed by hinted cost optimization."""
    if not r.safe_scaling or not r.ids or time.monotonic() + 0.25 >= stop:
        return False
    if len(r.ids) > 400000 or r.nnz + r.base_nnz > 6000000:
        return False

    costs = [p.cost[j] for j in r.ids]
    if any(int(c) != c for c in costs):
        return False
    costs = [int(c) for c in costs]
    cost_gcd = 0
    for c in costs:
        cost_gcd = math.gcd(cost_gcd, abs(c))
    if cost_gcd > 1:
        costs = [c // cost_gcd for c in costs]
    if sum(abs(c) for c in costs) > (1 << 60):
        return False

    from ortools.sat.python import cp_model

    if time.monotonic() + 0.15 >= stop:
        return False

    model = cp_model.CpModel()
    x = []
    for k in range(len(r.ids)):
        if k % 2048 == 0 and time.monotonic() >= stop:
            return False
        x.append(model.new_bool_var(""))

    for i, row in enumerate(r.rows):
        if i % 512 == 0 and time.monotonic() >= stop:
            return False
        model.add_exactly_one([x[k] for k in row])

    for indices, coeff, lo, hi in r.scaled_bases:
        if time.monotonic() >= stop:
            return False
        expr = cp_model.LinearExpr.weighted_sum(
            [x[k] for k in indices], coeff
        )
        model.add_linear_constraint(expr, lo, hi)

    if not p.m and not r.fixed and x:
        model.add_bool_or(x)

    if time.monotonic() + 0.1 >= stop:
        return False

    class IncumbentCallback(cp_model.CpSolverSolutionCallback):
        def __init__(self, first_only):
            super().__init__()
            self.first_only = first_only
            self.last_check = -1.0
            self.saved = False

        def on_solution_callback(self):
            try:
                now = time.monotonic()
                if now >= stop:
                    self.stop_search()
                    return
                # Always capture the first solution; throttle subsequent
                # Python extraction for very large models.
                if self.saved and now - self.last_check < 0.08:
                    return
                self.last_check = now
                chosen = list(r.fixed)
                chosen.extend(
                    r.ids[k] for k, var in enumerate(x)
                    if self.value(var)
                )
                accepted = p.consider(chosen)
                self.saved = self.saved or accepted
                if self.first_only and p.best is not None:
                    self.stop_search()
            except Exception:
                return

    def run(seconds, first_only, phase):
        if seconds <= 0.04 or time.monotonic() + 0.05 >= stop:
            return None
        solver = cp_model.CpSolver()
        params = solver.parameters
        params.num_workers = 2
        params.random_seed = 4271 + phase
        params.log_search_progress = False
        params.stop_after_first_solution = first_only
        params.max_memory_in_mb = 2100

        if first_only:
            params.linearization_level = 0
            if len(x) > 30000:
                params.cp_model_probing_level = 0
                params.symmetry_level = 0
        elif len(x) > 80000:
            params.cp_model_probing_level = 1
            params.symmetry_level = 0

        callback = IncumbentCallback(first_only)
        allowed = min(seconds, stop - time.monotonic() - 0.12)
        if allowed <= 0.04:
            return None
        params.max_time_in_seconds = allowed
        status = solver.solve(model, callback)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            try:
                chosen = list(r.fixed)
                chosen.extend(
                    r.ids[k] for k, var in enumerate(x)
                    if solver.value(var)
                )
                p.consider(chosen)
            except Exception:
                pass
        return status

    if p.best is None:
        remain = stop - time.monotonic()
        feasibility_budget = min(8.0, max(0.3, 0.22 * remain))
        status = run(feasibility_budget, True, 0)
        if status == cp_model.MODEL_INVALID:
            return False
        if status == cp_model.INFEASIBLE:
            return True

    if time.monotonic() + 0.15 >= stop:
        return True

    if not any(costs) and p.best is not None:
        p.proved = True
        return True

    # A complete feasible hint is rebuilt in the reduced indexing. An early
    # construction may have used a dominated duplicate; map it to the
    # cheapest representative before adding the hint.
    if p.best is not None:
        chosen = set(p.best)
        available = set(r.ids)
        fixed_set = set(r.fixed)
        outside = chosen - available - fixed_set

        if outside:
            signatures = {}
            for j in outside:
                if p.columns[j]:
                    key = (
                        p.columns[j],
                        tuple(row[j] for row, _, _ in p.bases),
                    )
                    signatures[key] = j
            for k, j in enumerate(r.ids):
                if k % 2048 == 0 and time.monotonic() >= stop:
                    return True
                if not signatures:
                    break
                if not p.columns[j]:
                    continue
                key = (
                    p.columns[j],
                    tuple(row[j] for row, _, _ in p.bases),
                )
                old = signatures.pop(key, None)
                if old is not None:
                    chosen.discard(old)
                    chosen.add(j)

        hinted = list(r.fixed) + [j for j in r.ids if j in chosen]
        if p.validate(hinted):
            p.consider(hinted)
            chosen = set(hinted)
            for k, j in enumerate(r.ids):
                if k % 2048 == 0 and time.monotonic() >= stop:
                    return True
                model.add_hint(x[k], int(j in chosen))

    if time.monotonic() + 0.1 >= stop:
        return True

    objective = cp_model.LinearExpr.weighted_sum(x, costs)
    model.minimize(objective)

    # With no solution after the initial satisfaction phase, allow the
    # objective-guided portfolio and its LP reasoning to search as well.
    remaining = stop - time.monotonic()
    if p.best is None and remaining > 12.0:
        opt_seconds = 0.67 * remaining
    else:
        opt_seconds = remaining

    status = run(opt_seconds, False, 1)
    if status == cp_model.MODEL_INVALID:
        return False
    if status == cp_model.OPTIMAL and p.best is not None:
        p.proved = True
        return True

    if time.monotonic() + 0.4 < stop:
        if p.best is None:
            # Leave the remaining time for another independent backend.
            return False
        if status == cp_model.FEASIBLE or status == cp_model.UNKNOWN:
            model.clear_hints()
            chosen = set(p.best)
            for k, j in enumerate(r.ids):
                if k % 2048 == 0 and time.monotonic() >= stop:
                    return True
                model.add_hint(x[k], int(j in chosen))
            status = run(stop - time.monotonic(), False, 2)
            if status == cp_model.OPTIMAL:
                p.proved = True
    return True


def _milp_fallback(p, r, stop):
    """Sparse SciPy/HiGHS fallback for unsafe integer scales or CP failure."""
    if time.monotonic() + 0.5 >= stop or not r.ids:
        return
    if len(r.ids) > 450000 or r.nnz + r.base_nnz > 7500000:
        return

    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.optimize import milp, LinearConstraint, Bounds

    if time.monotonic() + 0.25 >= stop:
        return

    nc = len(r.ids)
    extra_nonempty = int(not p.m and not r.fixed)
    nr = len(r.rows) + len(r.base_rows) + extra_nonempty
    nnz = r.nnz + r.base_nnz + extra_nonempty * nc

    indptr = np.empty(nr + 1, dtype=np.int32)
    indices = np.empty(nnz, dtype=np.int32)
    data = np.ones(nnz, dtype=np.float64)
    lower = np.ones(nr, dtype=np.float64)
    upper = np.ones(nr, dtype=np.float64)
    indptr[0] = 0
    pos = 0
    row_num = 0

    for i, row in enumerate(r.rows):
        if i % 1024 == 0 and time.monotonic() >= stop:
            return
        end = pos + len(row)
        indices[pos:end] = row
        pos = end
        row_num += 1
        indptr[row_num] = pos

    for idx, weights, lo, hi in r.base_rows:
        if time.monotonic() >= stop:
            return
        end = pos + len(idx)
        indices[pos:end] = idx
        # Scale small coefficients up where helpful, without weakening the
        # independently checked original base constraints.
        largest = max(weights, default=1.0)
        factor = min(1e6, max(1.0, 10.0 / max(largest, 1e-30)))
        data[pos:end] = np.asarray(weights, dtype=np.float64) * factor
        lower[row_num] = lo * factor
        upper[row_num] = hi * factor
        pos = end
        row_num += 1
        indptr[row_num] = pos

    if extra_nonempty:
        indices[pos:pos + nc] = np.arange(nc, dtype=np.int32)
        upper[row_num] = float(nc)
        row_num += 1
        indptr[row_num] = pos + nc

    matrix = csr_matrix(
        (data, indices, indptr), shape=(nr, nc)
    ).tocsc()
    objective = np.asarray([p.cost[j] for j in r.ids], dtype=np.float64)
    integrality = np.ones(nc, dtype=np.uint8)
    bounds = Bounds(np.zeros(nc), np.ones(nc))
    constraints = [LinearConstraint(matrix, lower, upper)]

    for attempt in range(3):
        remaining = stop - time.monotonic() - 0.25
        if remaining <= 0.1:
            break

        result = milp(
            c=objective,
            integrality=integrality,
            bounds=bounds,
            constraints=constraints,
            options={
                "time_limit": remaining,
                "mip_rel_gap": 0.0,
                "presolve": True,
                "disp": False,
            },
        )

        values = getattr(result, "x", None)
        if values is None or not np.all(np.isfinite(values)):
            break
        rounded = np.rint(values)
        if np.max(np.abs(values - rounded), initial=0.0) > 1e-4:
            break

        selected_local = np.flatnonzero(rounded > 0.5)
        candidate = list(r.fixed)
        candidate.extend(r.ids[int(k)] for k in selected_local)
        if p.validate(candidate):
            p.consider(candidate)
            if result.status == 0:
                p.proved = True
            break

        # A floating-point incumbent can lie just outside a rational bound.
        # Exclude only that exact binary vector and retry if time permits.
        if time.monotonic() + 0.3 >= stop or nc > 150000:
            break
        signs = np.full(nc, -1.0, dtype=np.float64)
        signs[selected_local] = 1.0
        nogood = csr_matrix(signs.reshape(1, -1))
        constraints.append(
            LinearConstraint(nogood, -np.inf, float(len(selected_local) - 1))
        )


def _pipeline(p, deadline):
    """Time allocation and backend selection under one global deadline."""
    now = time.monotonic()
    if now >= deadline:
        return

    try:
        _early_construction(p, min(deadline, now + 0.35))
    except Exception:
        pass

    if p.proved or time.monotonic() >= deadline:
        return

    try:
        r = _reduce(p, deadline)
    except Exception:
        return

    if r.contradiction or time.monotonic() >= deadline:
        return

    if not r.ids:
        p.consider(r.fixed)
        if p.best is not None:
            p.proved = True
        return

    # The first construction pass is intentionally short: difficult
    # instances should reach the native solver with almost all time intact.
    now = time.monotonic()
    construct_budget = min(0.85, max(0.0, 0.06 * (deadline - now)))
    construct_stop = min(deadline, now + construct_budget)

    if p.best is None:
        try:
            _greedy_residual(
                p, r, min(construct_stop, now + 0.20)
            )
        except Exception:
            pass

    if p.best is None and time.monotonic() < construct_stop:
        try:
            _bitset_search(p, r, construct_stop)
        except Exception:
            pass

    if time.monotonic() + 0.25 >= deadline:
        return

    handled = False
    try:
        handled = _cp_sat(p, r, deadline)
    except Exception:
        handled = False

    if not p.proved and not handled and time.monotonic() + 0.5 < deadline:
        try:
            _milp_fallback(p, r, deadline)
        except Exception:
            pass

    # If both native backends were unavailable, retain an inexpensive
    # independent construction path while there is still search time.
    if p.best is None and time.monotonic() + 0.2 < deadline:
        try:
            _bitset_search(p, r, min(deadline, time.monotonic() + 2.0))
        except Exception:
            pass
# EVOLVE-BLOCK-END


def solve(instance: dict, time_limit_s: int) -> dict:
    start = time.monotonic()
    deadline = start + time_limit_s - max(3, 0.15 * time_limit_s)

    p = None
    n = 0
    try:
        n = int(instance["dimensions"]["num_cols"])
        # Reserve additional time inside the prescribed deadline for
        # validation, dense decision reconstruction and Python handoff.
        reserve = min(
            max(0.25, 0.18 + n * 0.000003),
            max(0.25, (deadline - start) * 0.15),
        )
        search_deadline = deadline - reserve
        p = _Problem(instance, search_deadline)
        try:
            _pipeline(p, search_deadline)
        except Exception:
            pass
    except Exception:
        pass

    if p is not None and p.best is not None:
        try:
            if p.validate(p.best):
                return p.output()
        except Exception:
            # The incumbent was already checked on insertion. Preserve it
            # if a later validation or reconstruction operation failed.
            try:
                return p.output()
            except Exception:
                pass

    try:
        return _empty_output(n)
    except Exception:
        return {
            "objective_value": 0.0,
            "selected_rotations": [],
            "variable_values": {},
        }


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
