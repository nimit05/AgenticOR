"""Reliability-aware, progressive selection between solver versions (improvement items 5, 15 and 18).

Standard library only. The coordinator uses it for every replacement decision: the improve phase's comparison
(B, I, H..., C, HC) and the release contest between a new verified version and the published one
(fora.release). Every contender runs on the same cases, limits and repeats (a head-to-head); the anchor is the
version that would stay (the incumbent, or the published release).

Order of a decision:
  1. Screen (progressive evaluation): every challenger and the anchor run on a few small or cheap cases with
     reduced limits (`screen_cases`, `screen_share` of the limit, at least `screen_min_s`). A challenger that
     fails a screen case the anchor solved, fails a public case, or whose paired screen score is more than
     `screen_tolerance` below the anchor's is out; at most `finalists` survivors go on.
  2. Full evaluation: the anchor and the survivors on every selection case at full limits, plus `repeats`
     reruns of a `repeat_cases` subset (with a new seed per rerun when solve() takes a `seed` parameter,
     otherwise as is) to measure run-to-run variability.
  3. Hard gates (feasibility first): every public case, every sealed case known to be feasible, every case
     known to be feasible (witnessed, baseline-solved, regression, tiny, or solved by the anchor in this very
     comparison), in every run; no missing output on such cases; no empty or near-empty decisions on them
     (fora.feasibility; this is how a blocking regression case blocks); a runtime margin of at least `min_margin`.
  4. Ranking and acceptance: the weighted mean score (case-class weights, `weights`), the worst case, the
     runtime margin. A challenger replaces the anchor only when its weighted mean gain exceeds both the
     threshold and the measured run-to-run noise, and no case gets worse than `worst_drop` / its class
     weight. Feasibility always counts fully, whatever the class weight.

Case classes: public, validation, adversarial (validation twins of A6's adversarial defeats, names "adv-..."),
tiny, regression, stress (sealed: A5's C2 set and the C5 final set), train. Rows the host slept through
(fora.engine HOST_SLEPT) are not measurements: they are left out of every gate and score, pairwise.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace
from pathlib import Path

from fora import feasibility
from fora.types import (CRASH, INVALID_JSON, MEMORY, NO_OUTPUT, PUBLIC, REGRESSION, STRESS, TIMEOUT, TINY,
                        TOO_LARGE, TRAIN, VALIDATION, Case, Report, RunResult, score)

MISSING = frozenset({CRASH, TIMEOUT, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE})  # no usable output
CLASSES = ("public", "validation", "adversarial", "tiny", "regression", "stress", "train")
DEFAULTS = {
    # Objective-quality weight per case class (feasibility always counts fully). Public and validation cases
    # resemble the private instances; adversarial twins and sealed stress cases are extreme by construction;
    # tiny cases are correctness checks that most solvers answer optimally.
    "weights": {"public": 1.0, "validation": 1.0, "adversarial": 0.25, "tiny": 0.25, "regression": 0.5,
                "stress": 0.5, "train": 0.0},
    "repeats": 1,             # reruns of the variability subset per contender
    "repeat_cases": 2,        # cases in the variability subset (public first, the cheapest)
    "worst_drop": 0.05,       # largest allowed per-case score drop at weight 1 (scaled by 1 / class weight)
    "min_margin": 0.05,       # 1 - max(seconds / limit) over every run must stay at least this
    "screen": True,           # progressive evaluation in the comparison and in A3/A4's evaluator
    "screen_share": 0.25,     # screen limit = max(screen_min_s, share x limit), never above the limit
    "screen_min_s": 5,
    "screen_cases": 3,        # the smallest public case, then the smallest weighted others
    "screen_tolerance": 0.02,  # paired screen score below 1 - tolerance (anchor = 1) is out
    "finalists": 2,           # challengers that go on to the full evaluation
    "max_challengers": 6,     # A3 candidates (and others) entering the screen
    "sealed": True,           # the sealed C2 stress set joins the full evaluation (feasibility gate)
}


def section(settings, name: str) -> dict:
    """A raw fora.toml section (with --set overrides) from fora.config.Settings, {} when absent."""
    extra = getattr(settings, "extra", None) or {}
    value = (extra.get("sections") or {}).get(name)
    return dict(value) if isinstance(value, dict) else {}


@dataclass
class Policy:
    weights: dict = field(default_factory=lambda: dict(DEFAULTS["weights"]))
    threshold: float = 0.0
    repeats: int = DEFAULTS["repeats"]
    repeat_cases: int = DEFAULTS["repeat_cases"]
    worst_drop: float = DEFAULTS["worst_drop"]
    min_margin: float = DEFAULTS["min_margin"]
    screen: bool = DEFAULTS["screen"]
    screen_share: float = DEFAULTS["screen_share"]
    screen_min_s: int = DEFAULTS["screen_min_s"]
    screen_cases: int = DEFAULTS["screen_cases"]
    screen_tolerance: float = DEFAULTS["screen_tolerance"]
    finalists: int = DEFAULTS["finalists"]
    max_challengers: int = DEFAULTS["max_challengers"]
    sealed: bool = DEFAULTS["sealed"]

    @staticmethod
    def from_settings(settings) -> "Policy":
        raw = section(settings, "selection")
        weights = dict(DEFAULTS["weights"]) | {k: float(v) for k, v in dict(raw.get("weights") or {}).items()}
        values = {k: raw.get(k, v) for k, v in DEFAULTS.items() if k != "weights"}
        budget = getattr(settings, "budget", {}) or {}
        return Policy(weights=weights, threshold=float(budget.get("threshold", 0.0)),
                      repeats=max(0, int(values["repeats"])), repeat_cases=max(0, int(values["repeat_cases"])),
                      worst_drop=float(values["worst_drop"]), min_margin=float(values["min_margin"]),
                      screen=bool(values["screen"]), screen_share=float(values["screen_share"]),
                      screen_min_s=max(1, int(values["screen_min_s"])), screen_cases=max(0, int(values["screen_cases"])),
                      screen_tolerance=float(values["screen_tolerance"]), finalists=max(1, int(values["finalists"])),
                      max_challengers=max(1, int(values["max_challengers"])), sealed=bool(values["sealed"]))

    def weight(self, case: Case | str) -> float:
        kind = case if isinstance(case, str) else case_class(case)
        return float(self.weights.get(kind, 1.0))

    def screen_limit(self, limit: int) -> int:
        return int(min(limit, max(self.screen_min_s, round(limit * self.screen_share))))

    def screen_config(self) -> dict:
        """What A3/A4's evaluator needs (the evolve job's "screen" field)."""
        return {"enabled": self.screen, "cases": self.screen_cases, "share": self.screen_share,
                "min_s": self.screen_min_s, "tolerance": self.screen_tolerance}


def case_class(case: Case) -> str:
    if case.kind == VALIDATION and case.name.startswith("adv-"):
        return "adversarial"
    return {PUBLIC: "public", VALIDATION: "validation", TINY: "tiny", REGRESSION: "regression", STRESS: "stress",
            TRAIN: "train"}.get(case.kind, case.kind)


def _size(case: Case) -> int:
    try:
        return Path(case.path).stat().st_size
    except OSError:
        return 0


def screen_cases(cases: list[Case], policy: Policy) -> list[Case]:
    """The cheap first stage: the smallest public case, then the smallest weighted others (never sealed), each
    with its reduced limit. Empty when screening would not be cheaper than the full evaluation."""
    if not policy.screen or policy.screen_cases <= 0:
        return []
    pool = [c for c in cases if c.kind != STRESS and (c.kind == PUBLIC or policy.weight(c) > 0)]
    publics = sorted((c for c in pool if c.kind == PUBLIC), key=lambda c: (_size(c), c.name))
    others = sorted((c for c in pool if c.kind != PUBLIC), key=lambda c: (_size(c), c.time_limit, c.name))
    chosen = (publics[:1] + others + publics[1:])[:policy.screen_cases]
    reduced = [replace(c, time_limit=policy.screen_limit(c.time_limit)) for c in chosen]
    full = sum(c.time_limit for c in cases)
    if not reduced or sum(c.time_limit for c in reduced) >= 0.6 * full:
        return []  # nothing to save: the screen would cost about as much as the full run
    return reduced


def repeat_subset(cases: list[Case], policy: Policy) -> list[Case]:
    """Cases rerun to measure variability: weighted, not sealed, public first, cheapest limit then size."""
    if policy.repeats <= 0 or policy.repeat_cases <= 0:
        return []
    pool = [c for c in cases if c.kind != STRESS and policy.weight(c) > 0]
    pool.sort(key=lambda c: (c.kind != PUBLIC, c.time_limit, _size(c), c.name))
    return pool[:policy.repeat_cases]


def takes_seed(solver: str) -> bool:
    """solve() has a `seed` parameter (then reruns pass a new seed through the loader, fora.engine.compose)."""
    try:
        tree = ast.parse(solver)
    except SyntaxError:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "solve":
            names = [a.arg for a in node.args.args + node.args.kwonlyargs]
            return "seed" in names
    return False


# ------------------------------------------------------------------------------------------- measuring


def case_score(row: RunResult, reference: float | None, direction: str) -> float:
    """The official per-instance score with failures 0; a feasible result without a reference scores 1."""
    if not (row.ok and row.objective is not None):
        return 0.0
    return 1.0 if reference is None else score(row.objective, reference, direction)


def rows_by_case(runs: list[Report]) -> dict[str, list[RunResult]]:
    out: dict[str, list[RunResult]] = {}
    for report in runs:
        for row in report.results:
            out.setdefault(row.case, []).append(row)
    return out


def anchor_objectives(runs: list[Report]) -> dict[str, float]:
    """The anchor's objective per case (its first feasible run): the reference where no fixed one exists."""
    out: dict[str, float] = {}
    for report in runs:
        for row in report.results:
            if row.ok and row.objective is not None and row.case not in out:
                out[row.case] = row.objective
    return out


def profile(runs: list[Report], cases: list[Case], references: dict, fallback: dict, direction: str,
            policy: Policy) -> dict:
    """Per-case scores (mean over runs, failures 0) against the fixed `references`, else `fallback` (the
    anchor's objectives in the same comparison); weighted mean, worst case, runtime margin, variability."""
    by_case = rows_by_case(runs)
    meta = {c.name: c for c in cases}
    per_case: dict[str, dict] = {}
    for name, rows in by_case.items():
        measured = [r for r in rows if r.measured]
        case = meta.get(name) or Case(name, "", rows[0].limit, rows[0].kind)
        entry = {"class": case_class(case), "weight": policy.weight(case), "runs": len(measured),
                 "statuses": sorted({r.status for r in rows}), "unmeasured": len(rows) - len(measured)}
        if measured:
            ref = references[name] if name in references else fallback.get(name)
            values = [case_score(r, ref, direction) for r in measured]
            shares = [min(r.seconds / r.limit, 1.0) for r in measured if r.ok and r.limit]
            entry.update(score=sum(values) / len(values), spread=max(values) - min(values),
                         ok=all(r.ok for r in measured), any_ok=any(r.ok for r in measured),
                         time_share=max(shares) if shares else None)
        per_case[name] = entry
    weighted = [(e["weight"], e["score"]) for e in per_case.values() if "score" in e and e["weight"] > 0]
    total = sum(w for w, _ in weighted)
    mean = sum(w * s for w, s in weighted) / total if total else 0.0
    worst = min((s for _, s in weighted), default=0.0)
    shares = [e["time_share"] for e in per_case.values() if e.get("time_share") is not None]
    repeated = [e["spread"] for e in per_case.values() if e.get("runs", 0) > 1 and "spread" in e]
    seconds = [r.seconds for rows in by_case.values() for r in rows if r.measured and r.ok]
    peaks = [r.peak_mb for rows in by_case.values() for r in rows if r.peak_mb is not None]
    return {
        "mean": round(mean, 6), "worst": round(worst, 6),
        "margin": round(1.0 - max(shares), 4) if shares else 0.0,
        "time_share": round(sum(shares) / len(shares), 4) if shares else 1.0,
        "spread": round(sum(repeated) / len(repeated), 6) if repeated else 0.0,
        "repeated": len(repeated), "seconds": round(sum(seconds), 1),
        "peak_mb": max(peaks) if peaks else None,
        "failures": sum(1 for e in per_case.values() if e.get("runs") and not e.get("ok")),
        "timeouts": sum(1 for rows in by_case.values() for r in rows if r.status == TIMEOUT),
        "unmeasured": sum(e["unmeasured"] for e in per_case.values()),
        "per_case": per_case,
    }


def alias(names: list[str], sealed: set[str]) -> list[str]:
    """Case names fit for shared records: sealed names become a count."""
    shown = [n for n in names if n not in sealed]
    hidden = len(names) - len(shown)
    return shown + ([f"{hidden} sealed case(s)"] if hidden else [])


def feasibility_failures(runs: list[Report], cases: list[Case], *, known_feasible: set[str],
                         direction: str) -> list[str]:
    """Known-feasible cases on which a measured run has a feasibility failure (fora.feasibility.classify: empty
    or near-empty decisions far below the case's witness, a checker rejection, no usable output). One definition
    for the selection gate, the release gate and the coordinator's blocking regression cases."""
    meta = {c.name: c for c in cases}
    out = set()
    for name, rows in rows_by_case(runs).items():
        if name not in known_feasible:
            continue
        for r in rows:
            if r.measured and feasibility.is_feasibility_failure(
                    feasibility.classify(r, meta.get(name), direction=direction)["class"]):
                out.add(name)
    return sorted(out)


def gates(runs: list[Report], cases: list[Case], *, known_feasible: set[str], sealed: set[str], policy: Policy,
          margin: bool = True, stage: str = "", direction: str | None = None) -> list[str]:
    """Hard gates, feasibility first. A case counts as failed when any measured run of it failed. With
    `direction`, an answer the checker accepts but whose decisions are empty or near-empty, far below a known
    feasible solution of the case (fora.feasibility), fails the gate too: it scores like no answer."""
    by_case = rows_by_case(runs)
    meta = {c.name: c for c in cases}
    known_feasible = set(known_feasible) | {c.name for c in cases if (c.expected or {}).get("feasible") is True}
    failed = {name for name, rows in by_case.items() if any(r.measured and not r.ok for r in rows)}
    public = sorted(n for n in failed if (meta.get(n) and meta[n].kind == PUBLIC))
    unknown = {c.name for c in cases if c.kind in (TRAIN, VALIDATION, STRESS)
               and (c.expected or {}).get("feasible") is not True and c.name not in known_feasible}
    known = sorted(n for n in failed if n in known_feasible and n not in public)
    missing = sorted(n for n in failed if n not in unknown and n not in public
                     and any(r.status in MISSING for r in by_case[n] if r.measured))
    flaky = sorted(n for n, rows in by_case.items()
                   if len([r for r in rows if r.measured]) > 1 and len({r.ok for r in rows if r.measured}) > 1)
    suffix = f" {stage}" if stage else ""
    blockers = []
    if public:
        blockers.append(f"failed public cases {public}{suffix}")
    shown_known = [n for n in known if n not in sealed]
    if shown_known:
        blockers.append(f"failed known-feasible cases {shown_known}{suffix}")
    shown_missing = [n for n in missing if n not in sealed]
    if shown_missing:
        blockers.append(f"missing outputs {shown_missing}{suffix}")
    hidden = sorted({n for n in known + missing if n in sealed})
    if hidden:
        blockers.append(f"failed {len(hidden)} sealed known-feasible case(s){suffix}")
    if direction is not None:
        empty = [n for n in feasibility_failures(runs, cases, known_feasible=known_feasible, direction=direction)
                 if n not in failed]
        if empty:
            blockers.append(f"empty decisions on known-feasible cases {alias(empty, sealed)}{suffix}")
    if flaky:
        blockers.append(f"inconsistent across repeated runs (feasible in some, not in others): {alias(flaky, sealed)}")
    if margin:
        shares = [min(r.seconds / r.limit, 1.0) for rows in by_case.values() for r in rows
                  if r.measured and r.ok and r.limit]
        if shares and 1.0 - max(shares) < policy.min_margin:
            blockers.append(f"runtime margin {100 * (1 - max(shares)):.1f}% of the limit, below "
                            f"{100 * policy.min_margin:.0f}%")
    return blockers


# -------------------------------------------------------------------------------------------- deciding


def screen_verdict(challenger: Report, anchor: Report, cases: list[Case], *, known_feasible: set[str],
                   direction: str, policy: Policy) -> dict:
    """Stage 1 at reduced limits. Scores are paired: the anchor's screen objective is each case's reference
    (anchor = 1). Out when a gate fails (a case the anchor solved counts as known feasible) or the paired mean
    is below 1 - screen_tolerance."""
    solved = {r.case for r in anchor.results if r.ok}
    blockers = gates([challenger], cases, known_feasible=set(known_feasible) | solved, sealed=set(), policy=policy,
                     margin=False, stage="(screen at reduced limits)")
    refs = anchor_objectives([anchor])
    mine = profile([challenger], cases, {}, refs, direction, policy)
    theirs = profile([anchor], cases, {}, refs, direction, policy)
    passed = not blockers and mine["mean"] >= theirs["mean"] - policy.screen_tolerance
    if blockers:
        why = "screened out: " + "; ".join(blockers)
    elif not passed:
        why = (f"screened out: paired score {mine['mean']:.4f} vs incumbent {theirs['mean']:.4f} at reduced limits "
               f"(more than {policy.screen_tolerance} below)")
    else:
        why = f"screen passed: paired score {mine['mean']:.4f} vs incumbent {theirs['mean']:.4f}"
    return {"passed": passed, "why": why, "blockers": blockers, "mean": mine["mean"], "anchor_mean": theirs["mean"],
            "cases": [{"name": c.name, "limit": c.time_limit} for c in cases]}


def judge(challenger: dict, anchor: dict, policy: Policy, sealed: set[str] = frozenset()) -> dict:
    """Would `challenger` replace `anchor`? Both are profile() results (plus "blockers" for the challenger)
    on the same evidence. Returns {"accept", "why", "gain", "required", "noise", "worst_case"}."""
    gain = challenger["mean"] - anchor["mean"]
    noise = 0.5 * max(challenger.get("spread", 0.0), anchor.get("spread", 0.0))
    required = max(policy.threshold, noise)
    out = {"gain": round(gain, 6), "required": round(required, 6), "noise": round(noise, 6), "accept": False}
    if challenger.get("blockers"):
        return out | {"why": "blocked: " + "; ".join(challenger["blockers"])}
    worst_case, worst_excess = None, 0.0
    for name, mine in challenger["per_case"].items():
        theirs = anchor["per_case"].get(name)
        if not theirs or "score" not in mine or "score" not in theirs or mine["weight"] <= 0:
            continue
        drop = theirs["score"] - mine["score"]
        allowed = min(1.0, policy.worst_drop / mine["weight"])
        if drop > allowed and drop - allowed > worst_excess:
            worst_case, worst_excess = (name, mine["score"], theirs["score"], allowed), drop - allowed
    out["worst_case"] = None if worst_case is None else alias([worst_case[0]], set(sealed))[0]
    if gain <= required:
        detail = f"threshold {policy.threshold}" + (f", run-to-run noise {noise:.6f}" if noise > policy.threshold else "")
        return out | {"why": f"no reproducible gain: quality {challenger['mean']:.6f} vs incumbent "
                             f"{anchor['mean']:.6f} (gain {gain:.6f} <= required {required:.6f}: {detail})"}
    if worst_case is not None:
        name, mine, theirs, allowed = worst_case
        return out | {"why": f"worst-case regression on {out['worst_case']}: score {mine:.4f} vs incumbent "
                             f"{theirs:.4f} (drop {theirs - mine:.4f} > allowed {allowed:.4f})"}
    return out | {"accept": True, "why": (
        f"quality {challenger['mean']:.6f} vs incumbent {anchor['mean']:.6f} (gain {gain:.6f} > required "
        f"{required:.6f}); worst case {challenger['worst']:.4f} vs {anchor['worst']:.4f}; runtime margin "
        f"{100 * challenger['margin']:.0f}% vs {100 * anchor['margin']:.0f}%; spread {challenger['spread']:.4f}")}


def order(rows: list[dict], policy: Policy) -> list[dict]:
    """Accepted challengers, best first: weighted mean (within a `threshold` band of the best, ties broken by
    the worst case, then the runtime margin, then the run-to-run spread)."""
    pool, ordered = sorted(rows, key=lambda r: -r["mean"]), []
    while pool:
        band = [r for r in pool if pool[0]["mean"] - r["mean"] <= max(policy.threshold, 1e-12)]
        band.sort(key=lambda r: (-r["worst"], -r["margin"], r.get("spread", 0.0), -r["mean"]))
        ordered += band
        pool = [r for r in pool if r not in band]
    return ordered
