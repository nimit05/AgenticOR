"""Replay Crew search settings on paired development data. No generation or upload."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import geometric_mean

from harness import selection_winner, shortlist


def sign_test(wins, losses):
    """Exact one-sided probability of at least this many wins, excluding ties."""
    trials = wins + losses
    if trials == 0:
        return None
    return sum(math.comb(trials, k) for k in range(wins, trials + 1)) / 2**trials


def evaluate(path, size, training, blocks):
    """Rank a frozen path. A solver failure is explicit, a missing result is an error."""
    if not path["complete"]:
        raise ValueError("Incomplete generation path")
    labels = path["accepted"]
    if len(set(labels)) != len(labels) or not blocks:
        raise ValueError("Duplicate candidate or missing evaluation blocks")
    candidates = shortlist(labels, training, "minimize", size) if labels else []
    winners, costs = [], []
    seconds = 0.0
    for block in blocks:
        selection = {}
        for label in candidates:
            trial = block["selection"][label]
            seconds += trial["seconds"]
            if trial["rows"] is not None:
                selection[label] = trial["rows"]
        winner = selection_winner(selection, "minimize") if selection else None
        winners.append(winner)
        pair = block["validation"][winner] if winner else None
        if pair is None:
            costs.append(None)
        else:
            if set(pair) != {"bounded", "single"} or any(
                not math.isfinite(x) or x <= 0 for x in pair.values()
            ):
                raise ValueError("Expected two positive Crew validation costs")
            costs.append(geometric_mean(pair.values()))
    failures = costs.count(None)
    return {
        "seeds": path["seeds"],
        "iterations": path["iterations"],
        "shortlist": size,
        "calls": path["calls"],
        "candidates": candidates,
        "selection_checks": len(candidates) * len(blocks),
        "selection_seconds": seconds,
        "winners": winners,
        "block_costs": costs,
        "failures": failures,
        "cost": None if failures else geometric_mean(costs),
    }


def compare(row, reference):
    """One observation per paired block, even when both instances improved."""
    if row["failures"] or reference["failures"]:
        return None
    wins = ties = losses = 0
    for cost, prev in zip(row["block_costs"], reference["block_costs"], strict=True):
        if math.isclose(cost, prev, rel_tol=1e-12):
            ties += 1
        elif cost < prev:
            wins += 1
        else:
            losses += 1
    return {
        "cost_change_pct": (row["cost"] / reference["cost"] - 1) * 100,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def identity(data):
    """Tie confirmation to the same search paths, training data and comparator."""
    pool = {k: data[k] for k in ("slots", "paths", "training", "current")}
    raw = json.dumps(pool, sort_keys=True, allow_nan=False).encode()
    ids = [block["id"] for block in data["blocks"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Need distinct paired evaluation blocks")
    return {"pool": hashlib.sha256(raw).hexdigest(), "block_ids": ids}


def sweep(data):
    """Choose a setting on development blocks and freeze it before confirmation."""
    evidence = identity(data)
    slots = data["slots"]
    current = tuple(data["current"])
    if any(type(k) is not int or not 1 <= k <= slots for k in current):
        raise ValueError("Comparator outside search grid")
    rows = {}
    for seeds in range(1, slots + 1):
        path = data["paths"][str(seeds)]
        if path["seeds"] != seeds or path["iterations"] != slots - seeds:
            raise ValueError("Search paths must share a fixed proposal budget")
        for size in range(1, slots + 1):
            rows[seeds, size] = evaluate(path, size, data["training"], data["blocks"])
    eligible = [key for key, row in rows.items() if not row["failures"]]
    if not eligible:
        return dict(evidence, choice=None, reference=current, grid=list(rows.values()))
    choice = min(
        eligible,
        key=lambda key: (
            rows[key]["cost"],
            rows[key]["selection_checks"],
            rows[key]["calls"],
            key != current,
        ),
    )
    reference = current if current in eligible else choice
    for row in rows.values():
        row["comparison"] = compare(row, rows[reference])
    return dict(evidence, choice=choice, reference=reference, grid=list(rows.values()))


def confirm(data, frozen):
    """Only the preselected challenger and original setting use confirmation data."""
    evidence = identity(data)
    if evidence["pool"] != frozen["pool"] or not frozen["choice"]:
        raise ValueError("No frozen setting for this generation pool")
    if set(evidence["block_ids"]).intersection(frozen["block_ids"]):
        raise ValueError("Confirmation reused a development block")

    def replay(seeds, size):
        return evaluate(
            data["paths"][str(seeds)], size, data["training"], data["blocks"]
        )

    before = replay(*data["current"])
    after = replay(*frozen["choice"])
    result = compare(after, before)
    if result:
        result["p_lower"] = sign_test(result["wins"], result["losses"])
    return dict(evidence, current=before, challenger=after, comparison=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, help="Matched Crew development records")
    parser.add_argument("--confirm", type=Path, help="Frozen development grid JSON")
    args = parser.parse_args()
    data = json.loads(args.evidence.read_bytes())
    if args.confirm:
        report = confirm(data, json.loads(args.confirm.read_bytes()))
    else:
        report = sweep(data)
    print(json.dumps(report, indent=2, allow_nan=False))
