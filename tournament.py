"""Single-use, witnessed evaluation for adaptive solver replacement."""

import fcntl
import json
from statistics import fmean

from frontieror.checks import is_objective

from policy import Rejected, VerificationUnavailable, digest, score

MIN_GAIN = 0.0002
MAX_DROP = 0.05
RUNTIME_SHARE = 0.95
WEIGHTS = {"ordinary": 0.7, "adversarial": 0.3}


def evidence(folder, source_hash):
    """Bind a published solver to its selection decision and blind results."""
    names = (
        "inputs.json",
        "validation.json",
        "shortlist.json",
        "selection-started",
        "selection.json",
        "selection-rejections.json",
        "comparison.json",
        "winner.json",
        "blind.json",
    )
    try:
        records = {name: (folder / name).read_bytes() for name in names}
        if (
            json.loads(records["comparison.json"])["winner"] != source_hash
            or json.loads(records["winner.json"])["source_sha256"] != source_hash
            or source_hash not in json.loads(records["selection.json"])
        ):
            raise VerificationUnavailable("Inconsistent selection winner")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise VerificationUnavailable("Incomplete selection evidence") from exc
    return {name: digest(data) for name, data in records.items()}


def require_reserve(rows):
    for name, row in rows.items():
        if row["seconds"] > RUNTIME_SHARE * row["limit"]:
            raise Rejected(f"{name} exceeded the 95% time budget including startup")


def identity(path):
    data = json.loads(path.read_bytes())
    return digest(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def freeze(folder, history, slug, cases, calibration, *, replay=None):
    """Record all exposures before search. A timeout replay may reuse untouched cases."""
    seen = set()
    exposed = {}
    references = {}
    for split in ("train", "select", "blind"):
        for case in cases[split]:
            fingerprint = identity(case.path)
            if fingerprint in seen or case.name in exposed:
                raise VerificationUnavailable(
                    "Duplicate input across evaluation splits"
                )
            seen.add(fingerprint)
            exposed[case.name] = fingerprint
            if split != "select":
                continue
            entry = calibration[case.name]
            if (
                entry["input_sha256"] != digest(case.path.read_bytes())
                or entry["limit"] != case.time_limit_s
                or not is_objective(entry["witness"])
            ):
                raise VerificationUnavailable("Selection case differs from calibration")
            group = (
                "adversarial"
                if case.name
                in {"synthetic-select-adversarial", "synthetic-select-stress"}
                else "ordinary"
            )
            references[case.name] = {
                "group": group,
                "objective": entry["witness"],
                "limit": entry["limit"],
            }
    check_groups(references)
    manifest = {
        "cases": references,
        "exposures": exposed,
        "weights": WEIGHTS,
        "min_gain": MIN_GAIN,
        "max_drop": MAX_DROP,
        "runtime_share": RUNTIME_SHARE,
    }
    record = folder / "validation.json"
    # Coordinate searches across normal jobs and isolated benchmark projects.
    log = history / "validation" / slug
    log.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (log / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = set()
        for path in log.glob("*.json"):
            if replay is not None and path.stem == replay.name:
                if (
                    json.loads(path.read_bytes()) != manifest
                    or (replay / "selection-started").exists()
                ):
                    raise VerificationUnavailable("Calibration already used or changed")
                continue
            old.update(json.loads(path.read_bytes())["exposures"].values())
        # Backfill the earlier, unversioned adaptive jobs. Their raw input hashes
        # are supplemented by canonical JSON hashes when the case is available.
        for generation in [
            history / slug / "generation",
            *history.glob(f"benchmarks/*/runs/{slug}/generation"),
        ]:
            for prior in generation.glob("*/inputs.json"):
                if (
                    prior.parent in (folder, replay)
                    or (log / (prior.parent.name + ".json")).exists()
                ):
                    continue
                old.update(json.loads(prior.read_bytes()).values())
                for path in prior.parent.glob("generator-*/synthetic-*/instance.json"):
                    old.add(identity(path))
        for split in ("select", "blind"):
            for case in cases[split]:
                if exposed[case.name] in old or digest(case.path.read_bytes()) in old:
                    raise VerificationUnavailable(
                        "Previously exposed validation or blind case"
                    )
        encoded = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
        with (log / (folder.name + ".json")).open("xb") as output:
            output.write(encoded)
        record.write_bytes(encoded)
    return manifest


def check_groups(references):
    groups = {
        name: [k for k, r in references.items() if r["group"] == name]
        for name in WEIGHTS
    }
    if (
        len(groups["ordinary"]) < 3
        or len(groups["adversarial"]) < 2
        or sum(map(len, groups.values())) != len(references)
        or any(
            not is_objective(r["objective"])
            or not is_objective(r["limit"])
            or r["limit"] <= 0
            for r in references.values()
        )
    ):
        raise VerificationUnavailable(
            "Need three ordinary and two adversarial referenced cases"
        )
    return groups


def select(results, direction, references, prior=None):
    """Compare checker objectives on a fixed scale. Both repeats must be complete."""
    groups = check_groups(references)
    if (
        not results
        or (prior is not None and prior not in results)
        or direction not in ("maximize", "minimize")
    ):
        raise VerificationUnavailable("Incomplete comparison")
    sign = 1 if direction == "maximize" else -1
    metrics = {}
    for key, runs in results.items():
        if len(runs) != 2 or any(row.keys() != references.keys() for row in runs):
            raise VerificationUnavailable("Incomplete comparison")
        qualities = {group: [] for group in (*groups, "combined")}
        peak = 0
        for row in runs:
            normalized = {}
            for name, r in references.items():
                v = row[name]
                if (
                    v.get("limit") != r["limit"]
                    or not is_objective(v.get("objective"))
                    or not is_objective(v.get("seconds"))
                    or v["seconds"] < 0
                ):
                    raise VerificationUnavailable("Unmatched measurement")
                peak = max(peak, v["seconds"] / r["limit"])
                # A feasible witness need not be near-optimal. Avoid saturating
                # the quality metric when several solvers beat it by a factor of two.
                normalized[name] = 1 + sign * (v["objective"] - r["objective"]) / max(
                    1, abs(r["objective"])
                )
                if not is_objective(normalized[name]):
                    raise VerificationUnavailable("Nonfinite normalized quality")
            for group, names in groups.items():
                qualities[group].append(fmean(normalized[n] for n in names))
            qualities["combined"].append(
                sum(w * qualities[g][-1] for g, w in WEIGHTS.items())
            )
        metrics[key] = {**qualities, "peak_runtime_share": peak, "reasons": []}
        if peak > RUNTIME_SHARE:
            metrics[key]["reasons"].append("runtime reserve")
    if prior is not None:
        if metrics[prior]["reasons"]:
            raise VerificationUnavailable("Incumbent missed the runtime reserve")
        for key, m in metrics.items():
            if key == prior:
                continue
            m["worst_ratio"] = min(
                score(a[name]["objective"], b[name]["objective"], direction)
                for a, b in zip(results[key], results[prior], strict=True)
                for name in references
            )
            if m["worst_ratio"] < 1 - MAX_DROP:
                m["reasons"].append("case regression")
            for group in ("ordinary", "combined"):
                old, new = metrics[prior][group], m[group]
                noise = max(MIN_GAIN, abs(old[1] - old[0]), abs(new[1] - new[0]))
                gain = fmean(new) - fmean(old)
                m[group + "_gain"] = gain
                m[group + "_threshold"] = noise
                if gain <= noise + 1e-12:
                    m["reasons"].append(group + " gain within noise")
    eligible = [k for k, m in metrics.items() if not m["reasons"]]
    if not eligible:
        return None, metrics

    def order(k):
        m = metrics[k]
        return (
            fmean(m["combined"]),
            min(m["combined"]),
            fmean(m["ordinary"]),
            -m["peak_runtime_share"],
        )

    return max(eligible, key=order), metrics
