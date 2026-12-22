"""Development cases and output consistency checks for airline crew scheduling."""

import json
import math
from itertools import combinations
from random import Random

from frontieror.data import Instance

from policy import Rejected


def base_summary(data):
    """Describe interacting bounds without exposing choices or witness values."""
    if not isinstance(data, dict) or data.get("has_base_constraints") is not True:
        return None
    try:
        base = data["base_constraints"]
        rows = base["D_matrix"]["rows"]
        widths = [
            upper - lower
            for lower, upper in zip(
                base["lower_bounds_d1"], base["upper_bounds_d2"], strict=True
            )
        ]
        if (
            not widths
            or len(widths) != len(rows)
            or any(w < 0 or not math.isfinite(w) for w in widths)
            or any(len(row) != len(data["cost_vector"]) for row in rows)
        ):
            return None
        counts = [sum(x != 0 for x in col) for col in zip(*rows, strict=True)]
        return {
            "bounds": len(widths),
            "min_upper_minus_lower": min(widths),
            "max_upper_minus_lower": max(widths),
            "columns_affecting_multiple_bounds": sum(n > 1 for n in counts),
            "max_bounds_per_column": max(counts),
        }
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def make_case(rng, legs, rotations, bases=0, singletons=False):
    """Return a sparse instance and a separate feasible witness for tests."""
    if legs < 12 or legs % 4 or bases < 0 or bases > legs // 4:
        raise ValueError("Use a multiple of four legs with at least one group per base")
    if rotations < legs // 4 + (legs if singletons else 0):
        raise ValueError("Too few rotations for the requested design")

    order = list(range(legs))
    rng.shuffle(order)
    entries = []

    def add(rows, base, witness=False):
        hours = rng.randint(4, 18) / 4 + len(rows)
        cost = 25 + rng.randint(3, 22) * len(rows) + rng.randint(0, 24)
        entries.append((sorted(rows), cost, base, hours, witness))

    # Guarantee feasibility without exposing a distinguished ordering to the solver.
    for i in range(0, legs, 4):
        add(order[i : i + 4], (i // 4) % max(bases, 1), True)
    if singletons:
        for leg in order:
            add([leg], rng.randrange(max(1, bases)))
    while len(entries) < rotations:
        # Mix connections within a small time window with longer rotations.
        size = rng.randint(2, 7)
        width = min(legs, 16) if rng.random() < 0.65 else legs
        start = rng.randrange(legs)
        rows = [order[(start + j) % legs] for j in rng.sample(range(width), size)]
        add(rows, rng.randrange(max(1, bases)))
    rng.shuffle(entries)
    witness = [j for j, row in enumerate(entries) if row[-1]]
    constraints = None
    if bases:
        weights = [
            [hours if b == base else 0.0 for _, _, b, hours, _ in entries]
            for base in range(bases)
        ]
        totals = [sum(row[j] for j in witness) for row in weights]
        constraints = {
            "num_bases": bases,
            "num_constraints": bases,
            "D_matrix": {"rows": weights},
            "lower_bounds_d1": [t * 0.75 for t in totals],
            "upper_bounds_d2": [t * 1.25 for t in totals],
        }
    return {
        "dimensions": {"num_rows": legs, "num_cols": rotations},
        "cost_vector": [row[1] for row in entries],
        "constraint_matrix_A": {"columns": [row[0] for row in entries]},
        "has_base_constraints": bool(bases),
        "base_constraints": constraints,
    }, witness


def suites(folder, seed, limit):
    """Use short development runs and reserve full-length cases for the winner."""
    rng = Random(seed)
    splits = {"train": [], "select": [], "blind": []}
    for split, seconds, legs, rotations, bases, singletons in (
        ("train", 10, 96, 2200, 0, False),
        ("train", 10, 120, 3200, 3, True),
        ("select", 15, 120, 5000, 3, False),
        ("select", 15, 168, 42000, 0, True),
        ("blind", 60, 156, 9000, 4, False),
        ("blind", 60, 216, 50000, 0, True),
    ):
        data, _ = make_case(rng, legs, rotations, bases, singletons)
        path = folder / f"{split}-crew-{rotations}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        splits[split].append(Instance(path.stem, path, min(limit, seconds)))
    # Exercise the large-model path during development, before a failed
    # incumbent search can reach the final release checks. Keep the existing
    # random stream for the mixed-length cases above unchanged.
    for split, seconds, size in (("train", 10, 167), ("select", 15, 211)):
        data, _ = paired_groups(size, rng=rng)
        path = folder / f"{split}-crew-pairs.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        splits[split].append(Instance(path.stem, path, min(limit, seconds)))
    return splits


def paired_groups(size=365, *, rng=None, link_width=2):
    """Two odd groups of legs require one expensive inter-group rotation."""
    if size < 3 or size % 2 == 0 or link_width not in (2, 4):
        raise ValueError("Use odd groups of at least three legs")
    # Without the link each group would need to be partitioned into pairs
    # despite its odd size. With the link, consecutive local pairs suffice.
    labels = list(range(2 * size))
    if rng is None:
        rng = Random(49653)  # Preserve the original regression input byte for byte.
    else:
        rng.shuffle(labels)
    link = (*range(link_width - 1), size)
    rows = [(link, 120)]
    for start in (0, size):
        for pair in combinations(range(start, start + size), 2):
            rows.append((pair, rng.randint(20, 40)))
    rng.shuffle(rows)
    selected = [
        j
        for j, (pair, _) in enumerate(rows)
        if pair == link
        or (pair[0] >= link_width - 1 and pair[0] % size % 2 and pair[1] == pair[0] + 1)
    ]
    return {
        "dimensions": {"num_rows": size * 2, "num_cols": len(rows)},
        "cost_vector": [cost for _, cost in rows],
        "constraint_matrix_A": {
            "columns": [sorted(labels[i] for i in column) for column, _ in rows]
        },
        "has_base_constraints": False,
        "base_constraints": None,
    }, selected


def development_probes(rng):
    """New labeled cases only. Never borrow instances or witnesses from release checks."""
    for kind, size, width in [
        ("pairs", rng.randrange(109, 147, 2), 2),
        ("rare-link", rng.randrange(173, 201, 2), 4),
        ("large-pairs", rng.randrange(325, 357, 2), 2),
    ]:
        yield kind, paired_groups(size, rng=rng, link_width=width)
    yield "resources", make_case(rng, 156, 12500, 3, False)


def partition_probes(rng):
    for kind, case in development_probes(rng):
        yield "train", kind, case
    # Include resource-constrained cases at realistic sizes in quality comparisons.
    yield "select", "resources", make_case(rng, 196, 24000, 4, False)
    yield "blind", "resources", make_case(rng, 248, 46000, 5, False)


def labeled_solution(data, selected):
    chosen = set(selected)
    return {
        "objective_value": sum(data["cost_vector"][j] for j in chosen),
        "selected_rotations": sorted(chosen),
        "variable_values": {
            str(j): int(j in chosen) for j in range(data["dimensions"]["num_cols"])
        },
    }


def linked_triples():
    """Three groups of 40 legs can only be partitioned using the costly link."""
    # Each group has one leg left over modulo three. The link takes one
    # from each group, leaving 13 disjoint local triples per group.
    rows = [((0, 40, 80), 120, True)]
    for start in (0, 40, 80):
        for a, b, c in combinations(range(start, start + 40), 3):
            chosen = (a - start) % 3 == 1 and c == a + 2
            rows.append(((a, b, c), 20, chosen))
    rng = Random(4801)
    labels = list(range(120))
    rng.shuffle(labels)
    rng.shuffle(rows)
    selected = [j for j, (_, _, chosen) in enumerate(rows) if chosen]
    return {
        "dimensions": {"num_rows": 120, "num_cols": len(rows)},
        "constraint_matrix_A": {
            "columns": [sorted(labels[i] for i in triple) for triple, _, _ in rows]
        },
        "cost_vector": [cost for _, cost, _ in rows],
        "has_base_constraints": False,
        "base_constraints": None,
    }, selected


def four_leg_link():
    """The only connection covers three legs in one group and one in the other."""
    data, selected = paired_groups(167)
    cols = data["constraint_matrix_A"]["columns"]
    costs = data["cost_vector"]
    cols[cols.index([0, 167])] = [0, 1, 2, 167]
    selected.remove(cols.index([1, 2]))
    chosen = set(selected)
    order = list(range(len(cols)))
    Random(99203).shuffle(order)
    data["constraint_matrix_A"]["columns"] = [cols[j] for j in order]
    data["cost_vector"] = [costs[j] for j in order]
    return data, [j for j, old in enumerate(order) if old in chosen]


def regression_cases(folder, limit):
    """Repeatable, feasible release checks separate from training and selection."""
    cases = []
    for name, generate in (
        ("stress-four-leg-link", four_leg_link),
        ("stress-paired-groups", paired_groups),
        ("stress-linked-triples", linked_triples),
    ):
        data, _ = generate()
        path = folder / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        cases.append(Instance(path.stem, path, min(60, limit)))
    for seed, legs, rotations, bases, singles in (
        (270483, 200, 18000, 4, False),
        (913671, 216, 50000, 0, True),
        (536129, 216, 50000, 4, False),
        (836129, 640, 36000, 6, False),
    ):
        data, _ = make_case(Random(seed), legs, rotations, bases, singles)
        path = folder / f"stress-{legs}-{rotations}-{seed}.json"
        path.write_text(json.dumps(data, separators=(",", ":")))
        cases.append(Instance(path.stem, path, min(60, limit)))
    return cases


def verify_rotations(data, solution):
    """Check that both representations describe the same binary assignment."""
    n = data["dimensions"]["num_cols"]
    selected = solution.get("selected_rotations")
    values = solution.get("variable_values")
    if (
        not isinstance(selected, list)
        or not selected
        or any(type(j) is not int or not 0 <= j < n for j in selected)
        or len(set(selected)) != len(selected)
        or not isinstance(values, dict)
    ):
        raise Rejected("Invalid crew rotation IDs or variable values")
    chosen = {str(j) for j in selected}
    if not chosen.issubset(values) or any(
        not k.isascii()
        or not k.isdecimal()
        or len(k) > len(str(n))
        or str(int(k)) != k
        or int(k) >= n
        or type(v) not in (int, float)
        or v != int(k in chosen)
        for k, v in values.items()
    ):
        raise Rejected("Selected crew rotations disagree with variable values")
    return {"rotations": len(selected)}
