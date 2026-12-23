"""The hybrid strategy: price-guided ALNS (implementation plan task 13, "combine methods only after testing each one").
Standard library only: imported by the framework (Python 3.14) and importable by the OpenEvolve workers' interpreter
(Python 3.12). Generic: no problem or benchmark name appears here.

The framework writes no solver code. A hybrid solver is an ALNS solver (fora.alns: contract, layout, reward rules,
development diagnostics; alns.VARIANTS includes "hybrid") into which A2 integrates the prices of an APPROVED A4
decomposition proposal (fora.relaxation: C4-reviewed, every unproved claim removed; the prices are guidance only)
through a recorded reply. This module is the framework's side of that variant (a method whose strategy plan selects
"hybrid" while [strategy] hybrid, alns and relaxation are on):

  A2 build    A2_BUILD after the ALNS contract: the method is built as the UNPRICED ALNS first, the independently
              tested search the hybrid falls back to; no price is invented before A4's proposal is approved.
  A4          A4_NOTE after the proposal format: the same decomposition proposal (variant R uses it for relaxation with
              recovery), whose prices will also rank the contested resources.
  A2 combine  integrate_hybrid (fora.agents.a2_programmer, role a2:hybrid, INTEGRATION and TASK): the approved prices
              identify contested resources (the coupling constraints with a positive price, weighted by use); priced
              removal operators free the decisions contributing most to those conflicts, the existing repairs rebuild
              the neighbourhood and the complete validator and the recomputed ORIGINAL objective decide what is kept;
              priced and unpriced operators are mixed (the priced ones take at most ALNS_CONFIG["pricing"]["share"] of
              the choice, so a misleading price cannot monopolize the search); prices are refreshed only when enough
              time remains (refresh "every" moves, only with "min_left" of the search window and twice the last
              pricing pass left); a pricing failure switches pricing off and the unpriced search goes on with the best
              validated answer. Layout: fora.alns.layout(code, priced=True). The candidate (origin "A2+A4", variant
              "hybrid") binds the proposal like variant R (metrics["decomposition"]) and records metrics["hybrid"].
  A3          A3_PRICING in every level of a hybrid search whose parent carries a pricing section: the pricing section
              evolves too; the evaluator refuses a child that drops it (fora.alns.rejected).
  A5          C3_CHECK at C3 for a candidate with metrics["hybrid"] (c3_section).
  dev         the variant "HR" of a paired line's development comparison is built only after its parts were tested
              there (the unpriced ALNS body passed every development gate and R was measured), and the five-variant
              ablation (fora.ablation.five) decides whether combining them beats the stronger individual method.

Every model-facing text is in TEMPLATES, bound by the frozen protocol through fora.strategy.templates().
"""

from __future__ import annotations

import json

from fora import alns

VARIANT = "hybrid"
VERSION = 1
NAME = "HR"  # the development comparison's variant: H (A3's ALNS) combined with R (A4's approved prices)

# ------------------------------------------------------------------------------------------------ templates

A2_BUILD = """HYBRID (this method's strategy is hybrid: a price-guided ALNS, plan task 13). Build it now as the UNPRICED \
adaptive large neighbourhood search under the ALNS contract above: it is the independently tested search the hybrid \
falls back to. Do not invent prices or guess which resources are contested: A4 proposes a decomposition, A5 reviews it \
at C4, and only then are its prices integrated into this solver in a separate, reviewed step. Keep the removal \
operators parameterised so that a priced removal can be added beside them later; you may declare \
ALNS_CONFIG["pricing"] = {"enabled": false, "priced": [...], "share": ..., "refresh": {"every": ..., "min_left": ...}} \
already, but an unpriced build needs none."""

INTEGRATION = """Rules for the hybrid (price-guided ALNS; the approved proposal above is guidance only):
- Contested resources: the coupling constraints the proposal prices, ranked by price (a positive price on an \
inequality or a large one in absolute value on an equality) and by how much the current solution uses them. A price \
never becomes a hard constraint, never enters the objective of a kept answer and is never a reason to drop a legal \
decision; only the proposal's PROVED claims may prune or stop early.
- Priced removal operators (at least one) free the decisions that contribute most to the contested resources (price \
x use of each decision); the existing repairs rebuild the neighbourhood; the complete validator and the recomputed \
ORIGINAL objective decide whether the saved answer changes, exactly as for every other move.
- Mix priced and unpriced operators: every unpriced removal and repair stays, and the priced operators together take at \
most ALNS_CONFIG["pricing"]["share"] (< 1) of the selection probability, so a misleading price cannot monopolize the \
search. Reward them by the same rules as the others.
- Refresh the prices (the proposal's price loop: finite start, bounded scaled step, stop on the deadline and any \
invalid numeric state) every ALNS_CONFIG["pricing"]["refresh"]["every"] moves, and only when at least \
refresh["min_left"] of the search window AND twice the duration of the last pricing pass remain; count a refresh \
skipped for lack of time.
- If pricing fails (an exception, a NaN or infinite value, a pass cut by the deadline), switch pricing off for the rest \
of the run and continue with the unpriced search; the saved (best validated) answer is never lost.
- Layout: ALNS_CONFIG keeps every key of the ALNS layout and gains "pricing": {"enabled": true, "priced": [the priced \
operator names, each also in "weights"], "share": a number in (0, 1), "refresh": {"every": moves >= 1, "min_left": a \
number in [0, 1)}} (the price loop's parameters may follow) INSIDE the EVOLVE-BLOCK; the framework sets "enabled" to \
false for the unpriced comparison. solve() fills ALNS_STATS["pricing"] = {"enabled", "priced", "refreshes", "skipped" \
(refreshes skipped for lack of time), "failures", "fallback" (true once pricing was switched off), "seconds", \
"contested" (the most contested resources' identifiers, at most 8)} and still prints nothing."""

TASK = """## Task
Integrate the approved prices into the current solver as a hybrid: add the priced removal operator(s) and the price \
refresh to its adaptive large neighbourhood search, as the rules above say, and keep everything the solver already \
does that works (its construction, its unpriced operators, its validation, objective recomputation and output). The \
result must remain a complete, standalone solver under the contract and the ALNS layout."""

A3_PRICING = """# Hybrid (price-guided ALNS): what else you evolve
The parent integrates approved prices (ALNS_CONFIG["pricing"]). Evolve the priced operators, their share of the \
choice ("share", below 1: the unpriced operators always keep the rest) and the refresh rule ("refresh": every, \
min_left) inside the EVOLVE-BLOCKs; keep the pricing section, every unpriced operator and the fallback (pricing \
switched off after a failure, the saved answer kept). A price stays guidance: never a hard constraint, never part of a \
kept answer's objective. A change that drops the pricing section is rejected before running.

"""

A4_NOTE = """The plan selects the HYBRID strategy (price-guided ALNS): the same proposal also guides the solver's \
search. Besides the relaxation with recovery, A2 will use your prices to rank the contested resources (the priced \
coupling constraints, weighted by use) for removal operators that free the decisions contributing most to them, mixed \
with unpriced operators. Describe in "subproblems" and "recovery" how the prices are computed and refreshed and how the \
decisions using each priced constraint are identified. Prices remain guidance only."""

C3_CHECK = """The candidate is a HYBRID (price-guided ALNS, plan task 13): approved prices guide some removal \
operators. Check in the code: the priced operators are mixed with unpriced ones and their joint selection probability \
is capped by ALNS_CONFIG["pricing"]["share"] < 1; every unpriced operator stays; prices are refreshed only when enough \
time remains; a pricing failure switches pricing off and the unpriced search continues with the saved answer kept; a \
price never becomes a hard constraint, never enters a kept answer's objective and never prunes unless a PROVED claim \
allows it; every kept answer passes the complete validator with the original objective recomputed. A violation is a \
defect of the integration (owner A2)."""

TEMPLATES = {"a2_build": A2_BUILD, "a2_integration": INTEGRATION, "a2_task": TASK, "a3_pricing": A3_PRICING,
             "a4_note": A4_NOTE, "a5_candidate": C3_CHECK}


# ------------------------------------------------------------------------------------------- variant checks


def applies(selection_or_variant) -> bool:
    """A search (a strategy selection or its variant name) that follows the hybrid plan."""
    variant = selection_or_variant.get("variant") if isinstance(selection_or_variant, dict) else selection_or_variant
    return variant == VARIANT


def method_applies(method, values: dict) -> bool:
    """A2 builds `method` as the unpriced ALNS of a hybrid: its plan selects "hybrid" and the switches are on."""
    plan = getattr(method, "strategy", None)
    return isinstance(plan, dict) and plan.get("selected") == VARIANT and alns.method_applies(method, values)


def a2_section(method, values: dict) -> str:
    """A2's hybrid note after the ALNS contract for `method` ("" unless method_applies)."""
    return A2_BUILD if method_applies(method, values) else ""


def a3_section(selection: dict | None, seed_program: str = "") -> str:
    """A3's pricing rules for a hybrid search whose parent carries a pricing section; "" otherwise."""
    if not (selection and applies(selection)):
        return ""
    return A3_PRICING if alns.layout(seed_program or "")["pricing"] else ""


def a4_section(selection: dict | None) -> str:
    """A4's note for the proposal of a hybrid search; "" otherwise."""
    return "\n\n" + A4_NOTE if selection and applies(selection) else ""


def c3_section(record: dict | None) -> str:
    """A5's C3 section for a candidate that is a hybrid (its metrics["hybrid"]); "" otherwise."""
    if not isinstance(record, dict) or not record.get("alns_body"):
        return ""
    summary = {k: record.get(k) for k in ("version", "alns_body", "pricing", "proposal_sha256")}
    return "# Hybrid integrated by this candidate (plan task 13)\n" + json.dumps(summary, default=str) + "\n" + C3_CHECK


def alns_body(candidates) -> object | None:
    """The first of `candidates` (A3's best first, then the parent) whose body has a valid ALNS layout: the unpriced
    ALNS a hybrid combines (and falls back to). None without one."""
    for cand in candidates:
        if cand is not None and alns.layout(getattr(cand, "solver", "") or "")["ok"]:
            return cand
    return None


def record(base, proposal: dict, code: str) -> dict:
    """metrics["hybrid"] of a hybrid candidate: the ALNS body it combines, the proposal it is priced by, its pricing
    section (fora.alns.layout) and whether the unpriced fallback switch exists."""
    found = alns.layout(code, priced=True)
    return {"version": VERSION, "alns_body": getattr(base, "id", None), "proposal_sha256": proposal.get("sha256"),
            "proposal_version": proposal.get("version"), "pricing": found["pricing"], "layout_ok": found["ok"],
            "problems": found["problems"][:6], "unpriced": alns.unpriced(code)}
