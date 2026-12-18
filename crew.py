"""Development cases and output consistency checks for airline crew scheduling."""

import json
from random import Random

from frontieror.data import Instance

from policy import Rejected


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
    return splits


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
