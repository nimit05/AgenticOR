"""The line schedule of a paired run's track: how a track shares its time, A3/A4 iterations and A3/A4 calls between its
starting points ("lines", fora.coordinator._Run.LINES), and where building, repairing and checking stop.

Measured 22 December 2026 (runs/{nagy2015,barnhart2000,stocksim2026}/20261222-045427, bodur2017, fischetti1998): on
nearly every line A3 and A4 got 0 s and 0 calls, and the recorded line budgets had negative windows. The fresh line's
A1/A2 build and its C1 loops took the track's window before any search, the incumbent line then spent what was left
on references and checks, and the even split reserved both lines' development comparisons before either searched.
No run improved on an existing incumbent. This module fixes the rule; fora.coordinator applies it
(_Run._paired_body, _Run.develop_line, _Run.fresh_build_boundary, _Run.repair_fresh) and records it.

Deterministic: every function here is a pure function of the settings fixed at the track's first use (state "paired"
"schedule" "settings"), of the time left, and of the cases' limits and measured reference runs. No model decides
anything. The rule is part of the code the frozen protocol is bound to (fora.config.code_revision covers this file).

THE RULE (declared in fora.toml [paired], in state "paired" "schedule" and in every line's budget record):

1. The primary line. The incumbent line is primary whenever the track has a usable incumbent parent: the pinned
   eligible incumbent (an eligible control: editable, or a qualified replay control) recovered as an editable copy that
   reproduces the pinned bytes, or migrated by A2 through C2, runnable and passing its blocking regression check
   (_Run.check_incumbent_line). Without one the fresh line is primary, as before. Lines work in the order incumbent,
   fresh: the primary line first.
2. The protected search window. Every line with a usable parent is guaranteed `search_min_s` ([paired]
   search_min_minutes, default 15 min) for A3 and A4 (in parallel). A line's CLAIM is its references on the development
   cases, its protected window and its nomination reserve (the development comparison and the nominee reviews,
   _Run.nominate_reserve). Builds, repairs, references and checks never run into a claim held for another line:
   - while the incumbent line is expected to be primary, the fresh line's A1/A2 build and its C0-C2 checks (baseline
     phase) stop at the BOUNDARY = the track's deadline - (the improve phase's shared steps + the incumbent line's
     claim + the fresh line's own claim) (build_keep). A baseline verified (C2 PASS) by then is handed off as the
     fresh parent; otherwise the fresh line ends without a parent and its time passes to the incumbent line. No
     in-track guaranteed chain runs then: the pinned eligible incumbent is the problem's solver (finalize keeps the
     problem-level chain). Should the incumbent copy then prove unusable (its check, in the improve phase), the
     fresh line becomes primary and its build resumes there, bounded by the deadline only (_Run.resume_fresh_build);
   - the secondary fresh line's failure-driven repair runs at its turn, after the incumbent line, and stops where the
     work that FOLLOWS its blocking check begins (its references, the protected window the earlier line actually held
     for it, a reduced one passed through, and its nomination reserve; _Run.secondary_fresh_turn): the check spends
     its own allocation, so a claim of exactly the time left fits (incumbent-first/1 kept the whole claim, check
     included). A repaired (or unharmed) parent is handed off, otherwise the line ends without a parent;
   - a line's A4 admission and nomination (development comparison, A5's reviews) stop where the claims it held for
     the later lines begin (its search is bounded by its window): no stage consumes another line's hold;
   - a primary line's own steps (the fresh build and repair when no incumbent is usable, the incumbent copy's recovery,
     migration and check) run until the deadline, as before: no other claim is held against them, and a parent is
     what the protected window protects.
3. The split. When a line's references are measured, its window is fixed (window): its nomination reserve comes off,
   then its protected window, then each later line's claim (its references, its blocking check and its nomination
   reserve, plus its own protected window) is held when it still fits (a later line that cannot fit its claim plus
   the smallest useful search, floor_of: SEARCH_FLOOR_S or a protected window deliberately configured below it, holds
   nothing; one that fits only part of its protected window is held with that reduced window, labelled with its
   shortfall, never "guaranteed"); the time beyond all that is split by the lines'
   shares: with both lines active the incumbent line `1 - fresh_share` and the fresh line `fresh_share` ([paired]
   fresh_share, default 0.3). A3/A4 iterations are split the same way (split_count; at least one each), A3/A4 calls
   left likewise at each line's turn (portion_now). A line's unused time and calls pass to the next line. A line
   alone takes everything.
4. Visible. Each line's budget record (state "paired" "lines" <line> "budget", copied to paired.json
   "budget.tracks.<track>.line_budgets") holds its role, share, protected minimum, the protected part of its window
   (short_s, guaranteed), what it held for later lines and why, where its admission and nomination stopped
   ("bounded") and what A3/A4 actually did ("search": attempted, ran or why not, failures, window, iterations given,
   completed_iterations from worker reports when available, candidates, calls, elapsed seconds and A3's rounds);
   the secondary fresh line's turn ("turn": its claim, what
   it kept after its check, the protection granted); the baseline phase's boundary is in state "paired" "schedule"
   "build"; the log says "schedule: line window", "schedule: fresh build bounded" and, when a search cannot start,
   why.

Planner hooks: protected_minimum_s(cfg, lines) is the least development window a track needs for the protected search
windows of its starting points; fora.paired's budget planner keeps the development minimum at least this large
(declare_budget: the larger of it and [paired] dev_min_minutes). work_plan (WORK_RULE, below) is the work the planner
keeps for the tracks before dispatch, with the same formulas as the coordinator; its "variants_cap" reaches the
tracks' nomination reserve through budget.json "work" (fora.coordinator._Run.planned_work).
"""

from __future__ import annotations

import math

INCUMBENT, FRESH = "incumbent", "fresh"
ORDER = (INCUMBENT, FRESH)  # the order of work: the primary (incumbent) line first
PRIMARY, SECONDARY = "primary", "secondary"
SEARCH_MIN_MINUTES = 15.0  # [paired] search_min_minutes: the protected search window of a line with a usable parent
FRESH_SHARE = 0.3  # [paired] fresh_share: the fresh line's share beside a primary incumbent line
SEARCH_FLOOR_S = 120.0  # a search window shorter than this is not worth starting (= fora.coordinator.SEARCH_MIN_S)
AUDIT_ALLOWANCE_S = 300.0  # the improve phase's audit of A5's tests and its one correction (model calls only)
VERSION = "incumbent-first/2"  # /2: the secondary turn keeps only the work after its check; reduced holds labelled

RULE = ("incumbent-first/2: the incumbent line is primary whenever the track has a usable incumbent parent (the eligible "
        "pinned incumbent recovered or migrated, runnable and passing its blocking regression check); otherwise the "
        "fresh line is. Lines work in the order incumbent, fresh. Every line with a usable parent is guaranteed "
        "[paired] search_min_minutes for A3/A4; a line's claim is its references + that window + its nomination "
        "reserve. While the incumbent line is expected primary the fresh build (C0-C2) stops at the deadline minus "
        "the improve phase's shared steps and both lines' claims (a verified baseline by then is handed off, else the "
        "fresh line ends without a parent; no in-track chain runs; if the incumbent copy then proves unusable the fresh "
        "line becomes primary and its build resumes), and the secondary fresh line's repair runs at its "
        "turn and stops where the work after its blocking check begins (its references, the protected window actually "
        "held for it, its nomination reserve). At each line's turn: its nomination reserve, its protected window, "
        "then each later line's claim (with its own protected window, or a reduced one labelled with its shortfall) "
        "when it fits; the rest is split incumbent 1 - [paired] fresh_share, fresh fresh_share; A3/A4 iterations and "
        "calls likewise; a line's A4 admission and nomination stop where the later lines' holds begin; unused time and "
        "calls pass to the next line; a line alone takes everything.")


def params(cfg: dict | None) -> dict:
    """The rule's settings from [paired] (`cfg`): {"search_min_s", "fresh_share", "version"}. A missing or invalid
    value takes its default; fresh_share is clamped to [0, 1], the protected window to at least 0 s."""
    cfg = dict(cfg or {})
    try:
        minutes = float(cfg.get("search_min_minutes", SEARCH_MIN_MINUTES))
    except (TypeError, ValueError):
        minutes = SEARCH_MIN_MINUTES
    try:
        share = float(cfg.get("fresh_share", FRESH_SHARE))
    except (TypeError, ValueError):
        share = FRESH_SHARE
    if not math.isfinite(minutes):
        minutes = SEARCH_MIN_MINUTES
    if not math.isfinite(share):
        share = FRESH_SHARE
    return {"search_min_s": round(60.0 * max(0.0, minutes), 1), "fresh_share": round(min(1.0, max(0.0, share)), 4),
            "version": VERSION}


def primary(active) -> str | None:
    """The primary line among the lines with a usable parent: the incumbent line when it has one, else the fresh."""
    active = list(active)
    return INCUMBENT if INCUMBENT in active else (FRESH if FRESH in active else (active[0] if active else None))


def role(tag: str, active) -> str:
    return PRIMARY if tag == primary(active) else SECONDARY


def shares(active, fresh_share: float) -> dict[str, float]:
    """Each active line's declared share: both lines: incumbent 1 - fresh_share, fresh fresh_share; one line: all."""
    active = [t for t in ORDER if t in active] + [t for t in active if t not in ORDER]
    if INCUMBENT in active and FRESH in active:
        f = min(1.0, max(0.0, float(fresh_share)))
        out = {INCUMBENT: round(1.0 - f, 4), FRESH: round(f, 4)}
        return out | {t: 0.0 for t in active if t not in out}
    return {t: (1.0 if k == 0 else 0.0) for k, t in enumerate(active)}


def split_count(total: int, tag: str, active, fresh_share: float) -> int:
    """`tag`'s part of a fixed count (A3 or A4 iterations) between the active lines: the secondary fresh line
    floor(fresh_share x total), at least 1; the primary the rest, at least 1; a line alone all of it. 0 stays 0."""
    total = int(total)
    if total <= 0:
        return 0
    active = list(active)
    if not (INCUMBENT in active and FRESH in active):
        return total
    secondary = max(1, int(math.floor(min(1.0, max(0.0, float(fresh_share))) * total)))
    return secondary if tag == FRESH else max(1, total - secondary)


def portion_now(left: int, tag: str, remaining, weights: dict[str, float]) -> int:
    """`tag`'s part, at its turn, of what is left of a count (A3/A4 calls): `remaining` lists the lines still to work,
    `tag` first. Every later line keeps floor(its weight / the remaining weights x left); `tag` gets the rest (so the
    last line gets everything, including what earlier lines left unused)."""
    left = max(0, int(left))
    later = [t for t in remaining if t != tag]
    total = sum(max(0.0, float(weights.get(t, 0.0))) for t in [tag, *later])
    if not later or total <= 0:
        return left
    kept = sum(int(math.floor(max(0.0, float(weights.get(t, 0.0))) / total * left)) for t in later)
    return max(0, left - kept)


def floor_of(search_min_s: float) -> float:
    """The smallest search window worth starting: SEARCH_FLOOR_S, or a protected window deliberately configured below
    it ([paired] search_min_minutes > 0): the protection granted is passed through, never refused as too short."""
    search_min_s = float(search_min_s)
    return min(SEARCH_FLOOR_S, search_min_s) if search_min_s > 0 else SEARCH_FLOOR_S


def search_floor(cfg: dict | None) -> float:
    """floor_of the protected window [paired] `cfg` declares."""
    return floor_of(params(cfg)["search_min_s"])


def window(left: float, *, reserve: float, search_min_s: float, share: float, later=(),
           floor_s: float | None = None) -> dict:
    """A line's search window at its turn (rule point 3). `left`: seconds to the deadline after its references;
    `reserve`: its nomination reserve; `share`: its declared share; `later`: [{"tag", "claim_s" (references + blocking
    check + nomination reserve), "share"}] of the lines still to work, in order; `floor_s`: the smallest useful search
    (default floor_of(search_min_s)).

    Returns {"window_s", "protected_s", "spare_s" (left - reserve, may be negative), "extra_s" (beyond every
    protected window and held claim), "portion" (this line's part of the extra), "later": [{"tag", "claim_s",
    "held_s", "protected_s", "short_s", "guaranteed", "share", "why"}], "short_s" (how much of the protected minimum is
    missing, 0 when met), "guaranteed" (the whole protected minimum is granted)}. A later line's hold may carry a
    reduced protected window (what still fits): it is labelled reduced with its shortfall, never guaranteed."""
    floor_s = floor_of(search_min_s) if floor_s is None else float(floor_s)
    spare = float(left) - float(reserve)
    protected = min(float(search_min_s), max(0.0, spare))
    rest = max(0.0, spare - protected)
    held = []
    for m in later:
        claim = max(0.0, float(m.get("claim_s") or 0.0))
        if rest >= claim + floor_s:
            hold = claim + min(float(search_min_s), rest - claim)
            rest -= hold
            short = round(max(0.0, float(search_min_s) - (hold - claim)), 1)
            held.append({"tag": m.get("tag"), "claim_s": round(claim, 1), "held_s": round(hold, 1),
                         "protected_s": round(hold - claim, 1), "short_s": short, "guaranteed": short == 0.0,
                         "share": float(m.get("share") or 0.0),
                         "why": ("held: its claim and protected window fit after this line's protected window"
                                 if short == 0.0 else
                                 f"held with a reduced protected window: its claim and {hold - claim:.0f} s of its "
                                 f"{float(search_min_s):.0f} s fit after this line's protected window ({short:.0f} s "
                                 "short)")})
        else:
            held.append({"tag": m.get("tag"), "claim_s": round(claim, 1), "held_s": 0.0, "protected_s": 0.0,
                         "short_s": round(float(search_min_s), 1), "guaranteed": False,
                         "share": 0.0, "why": f"nothing held: its claim ({claim:.0f} s) and the smallest useful search "
                                              f"({floor_s:.0f} s) do not fit after this line's protected window "
                                              f"({rest:.0f} s left)"})
    weights = max(0.0, float(share)) + sum(h["share"] for h in held if h["held_s"] > 0)
    portion = 1.0 if weights <= 0 else max(0.0, float(share)) / weights
    value = protected + portion * rest
    short = round(max(0.0, float(search_min_s) - protected), 1)
    return {"window_s": round(value, 1), "protected_s": round(protected, 1), "spare_s": round(spare, 1),
            "extra_s": round(rest, 1), "portion": round(portion, 4), "later": held,
            "short_s": short, "guaranteed": short == 0.0}


def build_keep(*, shared_s: float, incumbent_claim_s: float, fresh_claim_s: float) -> float:
    """What the fresh build must leave before the deadline while the incumbent line is expected primary (rule point
    2): the improve phase's shared steps, the incumbent line's claim and the fresh line's own claim."""
    return max(0.0, float(shared_s)) + max(0.0, float(incumbent_claim_s)) + max(0.0, float(fresh_claim_s))


def claim(*, references_s: float, reserve_s: float, search_min_s: float, check_s: float = 0.0) -> float:
    """A line's claim: its references, its blocking check (a secondary line checks at its turn), its protected
    search window and its nomination reserve."""
    return max(0.0, float(references_s)) + max(0.0, float(check_s)) + max(0.0, float(search_min_s)) + \
        max(0.0, float(reserve_s))


def protected_minimum_s(cfg: dict | None, lines) -> float:
    """PLANNER HOOK (fora.paired.plan_budget / declare_budget, owned elsewhere): the protected search windows of a
    track's starting points, [paired] search_min_minutes x the number of lines. A track window below this sum plus
    the lines' references and nomination reserves cannot give every line its protected window; the planner should
    keep [paired] dev_min_minutes at least this large: fora.paired.declare_budget takes the larger of the two."""
    return params(cfg)["search_min_s"] * len(list(lines))


def describe(tag: str, plan: dict) -> str:
    """One log line for a line's window decision."""
    if plan.get("window_s") is None:
        return f"{tag} ({plan.get('role')}, share {plan.get('share')}): no wall-clock limit"
    held = "; ".join(f"{h['tag']}: {h['held_s']:.0f} s held ({h['protected_s']:.0f} s of it its protected window"
                     + (f", reduced: {h['short_s']:.0f} s short" if h.get("short_s") else "") + ")"
                     if h["held_s"] > 0 else f"{h['tag']}: {h['why']}" for h in plan.get("later") or [])
    short = f"; {plan['short_s']:.0f} s of the protected minimum missing (the track's time is spent)" \
        if plan.get("short_s") else ""
    return (f"{tag} ({plan.get('role')}, share {plan.get('share')}): window {plan['window_s']:.0f} s = protected "
            f"{plan['protected_s']:.0f} s + {plan['portion']:.2f} x {plan['extra_s']:.0f} s beyond the held claims; "
            f"nomination reserve {plan.get('reserve_s', 0):.0f} s" + (f"; {held}" if held else "") + short)


# ------------------------------------------------------------------------------------------- the planned work
# Implementation plan task 1 ("plan the actual work before dispatch"): the budget planner (fora.paired.declare_budget)
# keeps for the tracks the time their work needs, not only [paired] dev_min_minutes. Replay of 22 December at 5fb0fb2:
# the build boundary of both tracks of the four eligible incumbents (two extra scale cases) kept 108-117 minutes for the
# improve phase's shared steps and both lines' claims, while every track had at most 100 minutes: the fresh build had
# no time before it started. The same formulas as the coordinator (estimate, expect, nominate_reserve, build_boundary),
# on the cases known at launch.

PREPARE_MINUTES = 20.0  # [paired] prepare_minutes: the shared preparation (A5's kit and suites, A1's formulation, C0,
#                         A6's TRAIN) when no earlier run of the problem observed it (22 December: 6-27 minutes)
BUILD_MINUTES = 30.0  # [paired] build_minutes: the fresh line's A2 build through C1-C2, when not observed (8-41 minutes)
LEVELS = ("full", "no-ablation", "variants", "incumbent")  # the work levels tried in order (WORK_RULE); then
#                                                            "short", then a hold ("no-ablation" only with an ablation)
WORK_RULE = (
    "plan the work before dispatch (budget.json work): the shared preparation (A5's kit and suites, A1's formulation, "
    "C0, A6's TRAIN: the largest one observed in the problem's recent runs under the same registry key, else [paired] "
    "prepare_minutes), the audit of A5's tests, A6's loop against each reserved starting solver ([data.adversary] "
    "minutes), the fresh line's build through C2 (observed likewise, else [paired] build_minutes) and every reserved "
    "line's claim: its references and blocking checks (case limits), its protected search window ([paired] "
    "search_min_minutes) and its nomination reserve (B, the finalists and C/HC only where A4 may apply, on the "
    "development and sealed cases at 1.5 x the incumbent's observed seconds per case capped at the limit, plus half of "
    "[paired] nominate_minutes for the reviews). Levels, in order, each with the comparison reduced first (historical "
    "versions, then nominee slots down to one per author track; never the control): full; variants (every nomination "
    "reserves B and one finalist only); incumbent (beside a usable incumbent line, the secondary fresh line is not "
    "reserved: it builds and searches only on the time the incumbent line leaves). None fits: short (the 5fb0fb2 rule: "
    "the development minimum alone; each line records its shortfall), else the budget holds. Every unreserved line and "
    "reduced variant is listed with its reason. Plan task 13, with [strategy] hybrid on: HR joins each line's variants "
    "and the full level also reserves each line's five-variant development ablation (rounds x variants x one "
    "development stage at the same per-case rate); the no-ablation level drops it first (it then runs only on time "
    "left beyond the nominee reviews), before any variant is reduced")


def stage_s(limits, *, workers: int, seen: float | None = None, factor: float = 1.5) -> float:
    """One evaluation stage, as fora.coordinator._Run.estimate (`seen` None: every case to its limit) and expect (each
    case min(limit, factor x seen)): + 5 s per case, over the workers, + 15 s. No case: 0."""
    limits = [float(x) for x in limits or []]
    if not limits:
        return 0.0
    per = [(x if seen is None else min(x, factor * float(seen))) + 5.0 for x in limits]
    return round(sum(per) / max(1, int(workers)) + 15.0, 1)


def work_plan(cfg: dict | None, *, lines, dev, sealed, checks, workers: int, seen: float | None, finalists: int,
              cuts: dict, prepare_s: float, build_s: float, probe_s: float, audit_s: float = AUDIT_ALLOWANCE_S,
              migration_s: float = 0.0, level: str = "full", decomposition: dict | None = None,
              hybrid: dict | None = None, ablation: dict | None = None) -> dict:
    """The work a track's starting points `lines` need at `level` (WORK_RULE), on the case limits known at launch:
    `dev` (a line's development cases), `sealed` (the sealed C2 set), `checks` (the known-feasible blocking regression
    cases), `seen` (the incumbent's observed seconds per case, or None), `cuts` ({line: whether C/HC may run}),
    `decomposition` ({line: whether A4's decomposition variant R may run}, plan task 12; None: never), `hybrid`
    ({line: whether the hybrid variant HR may run}, plan task 13; None: never) and `ablation` ({"rounds": 1 + the
    [strategy] repeats, "variants": 6, "lines": {line: bool}}, plan task 13; None: never): reserved at the "full" level
    only, as rounds x variants x one development stage; every other level records it as not reserved.
    Returns {"level", "minimum_s", "shared": {...}, "lines": {line: {"reserved", "references_s", "check_s",
    "search_min_s", "variants", "reserve_s", "claim_s", "why"} (+ "ablation" with an ablation)}, "reduced": [reasons],
    "variants_cap"}."""
    p = params(cfg)
    review_s = 60.0 * float((cfg or {}).get("nominate_minutes", 8)) / 2
    lines = [t for t in ORDER if t in lines] + [t for t in lines if t not in ORDER]
    both = INCUMBENT in lines and FRESH in lines
    references = stage_s(dev, workers=workers)
    nominated = stage_s([*dev, *sealed], workers=workers, seen=seen)
    check = stage_s(checks, workers=workers)
    reduced: list[str] = []
    cap = None if level in ("full", "no-ablation") else 2  # no-ablation: every variant, no ablation reserved
    out_lines: dict = {}
    for tag in lines:
        reserved = not (level == "incumbent" and both and tag == FRESH)
        full_variants = 1 + int(finalists) + (2 if cuts.get(tag, True) else 0) + (1 if (decomposition or {}).get(tag)
                                                                                 else 0) + (1 if (hybrid or {}).get(tag)
                                                                                            else 0)
        variants = full_variants if cap is None else min(full_variants, cap)
        if variants < full_variants:
            reduced.append(f"{tag}: the nomination reserves {variants} of {full_variants} variants (B and one finalist; "
                           "the others run only on time left)")
        # the incumbent line checks the pinned bytes and its copy; the fresh line its own parent
        checks_s = (2 if tag == INCUMBENT else 1) * check
        reserve = variants * nominated + review_s
        study = None
        if ablation and (ablation.get("lines") or {}).get(tag, True):  # plan task 13: the development ablation
            rounds, many = int(ablation.get("rounds") or 1), int(ablation.get("variants") or 6)
            study = {"reserved": level == "full", "rounds": rounds, "variants": many,
                     "s": round(rounds * many * stage_s(dev, workers=workers, seen=seen), 1)}
            if study["reserved"]:
                reserve += study["s"]
            else:
                study["why"] = (f"{level}: not reserved (dropped before any variant); it runs only on time left beyond "
                                "the nominee reviews")
                reduced.append(f"{tag}: the five-variant development ablation is not reserved ({study['s']:.0f} s)")
        claim_s = references + checks_s + p["search_min_s"] + reserve
        row = {"reserved": reserved, "references_s": round(references, 1), "check_s": round(checks_s, 1),
               "search_min_s": p["search_min_s"], "variants": variants, "reserve_s": round(reserve, 1),
               "claim_s": round(claim_s, 1), "why": None} | ({"ablation": study} if study is not None else {})
        if not reserved:
            row["why"] = ("not reserved: the work of both lines does not fit the window even with reduced variants; "
                          "beside the usable incumbent line the fresh line builds and searches only on the time the "
                          "incumbent line leaves (its build stops at the boundary; its record says why it ended)")
            reduced.append(f"{tag}: {row['why']}")
        out_lines[tag] = row
    fresh_reserved = FRESH in out_lines and out_lines[FRESH]["reserved"]
    parents = sum(1 for row in out_lines.values() if row["reserved"])
    shared = {"prepare_s": round(float(prepare_s), 1), "audit_s": round(float(audit_s), 1),
              "probes_s": round(float(probe_s) * parents, 1), "migration_s": round(float(migration_s), 1),
              "build_s": round(float(build_s), 1) if fresh_reserved else 0.0}
    minimum = sum(shared.values()) + sum(row["claim_s"] for row in out_lines.values() if row["reserved"])
    return {"level": level, "minimum_s": round(minimum, 1), "shared": shared, "lines": out_lines, "reduced": reduced,
            "variants_cap": cap, "per_case": {"references_s": references, "nomination_stage_s": nominated,
                                              "check_s": check, "seen_s": seen}}


def levels_for(lines, *, ablation: bool = False) -> list[str]:
    """The work levels that apply to these starting points (the incumbent level only beside a fresh line; the
    no-ablation level only when a development ablation is planned, plan task 13)."""
    lines = list(lines)
    return [lv for lv in LEVELS if (lv != "incumbent" or (INCUMBENT in lines and FRESH in lines))
            and (lv != "no-ablation" or ablation)]
