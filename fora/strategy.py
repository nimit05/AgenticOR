"""Solver strategy plans (implementation plan task 10). Standard library only: imported by the framework (Python
3.14) and importable by the OpenEvolve workers' interpreter (Python 3.12).

A1 may attach a STRATEGY PLAN to a method (`Method.strategy`, a plain dict; `{}` is the legacy form and means "no
plan"). The plan says which strategy family the method's search should follow and what that search needs: the
applicable families ranked, why each of the six families (FAMILIES) fits or was skipped, the requirement ids the
search must keep satisfied, the feasible construction it starts from, the editable decisions, the moves with their
evaluation cost, the separable and coupling constraint requirements (the coupling ones are the candidates for
pricing, plan task 12), the recovery back to a fully validated answer, the stopping criteria, a resource estimate,
and an experiment with its hypothesis, baseline, success measure and abandonment rule. A plan adds a search strategy
to a method; it never replaces the method list, and the first frozen baseline still ends method cycling: the plan is
what carries the strategy past that point into A3's and A4's search.

Opt-in ([strategy] in fora.toml, everything off by default; the current behaviour is the control):
  plan        A1 writes plans and the selected plan reaches A2, A3, A4 and A5 (implied by any experiment switch)
  alns        A1 may select "alns" (plan task 11)
  relaxation  A1 may select "decomposition" (plan task 12)
  hybrid      A1 may select "hybrid" (plan task 13; needs alns and relaxation)
  seed, repeats   the seed schedule of the development variants (seed, seed + 1, ... : `repeats` seeds)
With every switch off no prompt, job, record or selection changes: A1 is not asked for a plan (a plan in its reply
is ignored), A2/A3/A4/A5 get no plan section, the coordinator passes no strategy to the searches and the A3 job has
no "strategy" field (tests/test_strategy_plan.DisabledModeTest).

Where a plan goes (enabled runs):
  A1   formulate/revise: STRATEGY_FORMAT is added to the reply format; parse_plan validates each method's plan; a
       revision that leaves a method's "strategy" out keeps the earlier plan of that method (by name)
  A2   build/repair/feasibility repair: the plan of the method being built (a2_section), with the standalone rules
  A3   the selected plan of the parent (select) in the "components" and "strategy" levels in full (a3_section; the
       formulation section is clipped), and job["strategy"]: variant, configuration, parent and seed; every evolved
       candidate records them in metrics["strategy"] even though it inherits its parent's method name
  A4   seed and research prompts: the coupling and separable constraints and the recovery (a4_section; guidance only);
       a "decomposition" selection opens A4's decomposition path (plan task 12: fora.relaxation, a4_research.paths), whose
       model-facing templates (relaxation.TEMPLATES) are bound with these
  A5   C0: every method's plan (plans_section); C1-C4: the candidate's plan (candidate_plan, a5_section)
  hybrid  a "hybrid" selection (plan task 13, fora.hybrid) follows the ALNS contract and opens A4's decomposition path;
       the paired development comparison combines the two as variant HR and runs the five-variant ablation
       (fora.ablation.five) with the seed schedule below
The protocol of a paired run binds protocol_entry(settings): the settings, template digests, seed schedule and the
disabled-mode behaviour (fora.paired.resolved_protocol "strategy").
"""

from __future__ import annotations

import ast
import hashlib
import json
import re

from fora import alns as _alns
from fora import hybrid as _hybrid
from fora import relaxation

PLAN_VERSION = 1
FAMILIES = ("constructive", "exact", "local-search", "alns", "decomposition", "hybrid")
CONTROL_FAMILIES = ("constructive", "exact", "local-search")  # always selectable when plans are on
EXPERIMENTS = {"alns": "alns", "decomposition": "relaxation", "hybrid": "hybrid"}  # family -> its [strategy] switch
MOVE_FAMILIES = ("local-search", "alns", "hybrid")  # a plan selecting one of these names at least one move
PRICED_FAMILIES = ("decomposition", "hybrid")  # ... one of these at least one coupling constraint
CONTROL = "control"  # the variant of a search that follows no plan (the current behaviour)
SWITCHES = ("plan", "alns", "relaxation", "hybrid")
DEFAULTS = {"plan": False, "alns": False, "relaxation": False, "hybrid": False, "seed": 1, "repeats": 3}
EXPERIMENT_KEYS = ("hypothesis", "baseline", "measure", "abandon")
TEXT_KEYS = ("construction", "recovery", "stopping", "resources")
MIN_TEXT = 12  # characters of a required free-text answer


class StrategyError(ValueError):
    """[strategy] in fora.toml is malformed."""


# ------------------------------------------------------------------------------------------------ settings


def _section(source) -> dict:
    """The raw [strategy] section: from fora.config.Settings (extra["sections"], --set overrides included) or a dict."""
    if source is None:
        return {}
    if isinstance(source, dict):
        value = source
    else:
        extra = getattr(source, "extra", None) or {}
        value = (extra.get("sections") or {}).get("strategy")
    return dict(value) if isinstance(value, dict) else {}


def settings(source) -> dict:
    """The effective [strategy] settings: DEFAULTS overlaid with the section. Raises StrategyError on an unknown key,
    a switch that is not true/false, a seed below 0, repeats below 1 or hybrid without both alns and relaxation."""
    raw = _section(source)
    unknown = sorted(k for k in raw if k not in DEFAULTS)
    if unknown:
        raise StrategyError(f"[strategy] has unknown key(s) {unknown}; known: {sorted(DEFAULTS)}")
    out = dict(DEFAULTS) | raw
    for key in SWITCHES:
        if not isinstance(out[key], bool):
            raise StrategyError(f"[strategy] {key} must be true or false, not {out[key]!r}")
    for key, low in (("seed", 0), ("repeats", 1)):
        if isinstance(out[key], bool) or not isinstance(out[key], int) or out[key] < low:
            raise StrategyError(f"[strategy] {key} must be an integer >= {low}, not {out[key]!r}")
    if out["hybrid"] and not (out["alns"] and out["relaxation"]):
        raise StrategyError("[strategy] hybrid needs alns and relaxation: a hybrid is compared with both methods it "
                            "combines (plan task 13)")
    return out


def on(values: dict) -> bool:
    """Plans are on: `plan` or any experiment switch."""
    return any(bool(values.get(k)) for k in SWITCHES)


def enabled(source) -> bool:
    """Plans are on in these settings. Malformed settings count as off here (the run start raises on them)."""
    try:
        return on(settings(source))
    except StrategyError:
        return False


def allowed(source) -> tuple[str, ...]:
    """The families A1 may select: the control families, then each experiment whose switch is on."""
    values = source if isinstance(source, dict) and set(DEFAULTS) <= set(source) else settings(source)
    return CONTROL_FAMILIES + tuple(f for f, switch in EXPERIMENTS.items() if values.get(switch))


def freeze(state: dict, source) -> dict:
    """The run's strategy settings, fixed at their first ENABLED use and reused by every later phase and resume (a
    fora.toml edit during a run changes nothing). With every switch off nothing is recorded (the control writes no new
    state). Returns the effective settings."""
    record = state.get("strategy") if isinstance(state.get("strategy"), dict) else None
    if record and isinstance(record.get("settings"), dict):
        return settings(record["settings"])
    values = settings(source)
    if on(values):
        state["strategy"] = {"version": PLAN_VERSION, "settings": dict(values), "templates": templates()}
    return values


# ----------------------------------------------------------------------------------------------- the plan


def _texts(value) -> str | None:
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        value = "\n".join(value)
    return value.strip() if isinstance(value, str) else None


def _ids(value, where: str, known: dict[str, str], *, kind: str | None = None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f'{where} must be a list of requirement ids like "R1"')
    ids = list(dict.fromkeys(v.strip().upper() for v in value if v.strip()))
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise ValueError(f"{where} names unknown requirement ids {unknown}")
    if kind is not None:
        wrong = [i for i in ids if known[i] != kind]
        if wrong:
            raise ValueError(f"{where} must name requirements of kind {kind!r}; {wrong} are not")
    return ids


def parse_plan(data, *, method: str, requirements: dict[str, str], allowed_families=FAMILIES) -> dict:
    """Validate one method's "strategy" object (STRATEGY_FORMAT) strictly; ValueError names the first defect.
    `requirements`: requirement id -> kind of the formulation; `allowed_families`: what may be selected. Returns the
    normalized plan (PLAN_VERSION)."""
    where = f'method "{method}": "strategy"'
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be an object")
    families = data.get("families")
    if isinstance(families, str):
        families = [families]
    if not isinstance(families, list) or not families or not all(isinstance(f, str) for f in families):
        raise ValueError(f'{where} "families" must be a non-empty list of strategy families {list(FAMILIES)}')
    families = list(dict.fromkeys(f.strip().lower() for f in families if f.strip()))
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        raise ValueError(f'{where} "families" names unknown families {unknown}; use {list(FAMILIES)}')
    selected = str(data.get("selected") or "").strip().lower()
    if selected not in families:
        raise ValueError(f'{where} "selected" must be one of its "families" {families}')
    if selected not in allowed_families:
        raise ValueError(f'{where} selects "{selected}", which is disabled in this run; select one of '
                         f"{list(allowed_families)} and explain the disabled families as skipped")
    considered = data.get("considered")
    if not isinstance(considered, list) or not all(isinstance(c, dict) for c in considered):
        raise ValueError(f'{where} "considered" must be a list of {{"family", "fits", "why"}} objects, one per family '
                         f"{list(FAMILIES)}")
    rows: dict[str, dict] = {}
    for row in considered:
        family = str(row.get("family") or "").strip().lower()
        if family not in FAMILIES:
            raise ValueError(f'{where} "considered" names an unknown family {family!r}')
        if family in rows:
            raise ValueError(f'{where} "considered" names {family} twice')
        fits = row.get("fits")
        why = _texts(row.get("why"))
        if not isinstance(fits, bool) or not why or len(why) < MIN_TEXT:
            raise ValueError(f'{where} "considered" {family}: "fits" must be true or false and "why" must say why it '
                             "fits this problem or why it was skipped")
        rows[family] = {"family": family, "fits": fits, "why": why}
    missing = [f for f in FAMILIES if f not in rows]
    if missing:
        raise ValueError(f'{where} "considered" must explain every family; missing {missing}')
    unfit = [f for f in families if not rows[f]["fits"]]
    if unfit:
        raise ValueError(f'{where} lists {unfit} in "families" but "considered" says they do not fit')
    needed = _ids(data.get("requirements"), f'{where} "requirements"', requirements)
    if not needed:
        raise ValueError(f'{where} "requirements" must name the requirement ids the search keeps satisfied')
    separable = _ids(data.get("separable"), f'{where} "separable"', requirements, kind="constraint")
    coupling = _ids(data.get("coupling"), f'{where} "coupling"', requirements, kind="constraint")
    both = sorted(set(separable) & set(coupling))
    if both:
        raise ValueError(f'{where}: {both} cannot be both "separable" and "coupling"')
    decisions = data.get("decisions")
    if isinstance(decisions, str):
        decisions = [decisions]
    if not isinstance(decisions, list) or not decisions or not all(isinstance(d, str) and d.strip() for d in decisions):
        raise ValueError(f'{where} "decisions" must list the editable decisions (what a move or subproblem changes)')
    moves = data.get("moves") or []
    if not isinstance(moves, list) or not all(isinstance(m, dict) for m in moves):
        raise ValueError(f'{where} "moves" must be a list of {{"name", "cost"}} objects')
    clean_moves = []
    for k, move in enumerate(moves, 1):
        name, cost = _texts(move.get("name")), _texts(move.get("cost"))
        if not name or not cost:
            raise ValueError(f'{where} move {k} needs a "name" and its evaluation "cost"')
        clean_moves.append({"name": name, "cost": cost})
    if selected in MOVE_FAMILIES and not clean_moves:
        raise ValueError(f'{where} selects {selected}: name at least one move with its evaluation cost')
    if selected in PRICED_FAMILIES and not coupling:
        raise ValueError(f'{where} selects {selected}: name the coupling constraint requirements it prices')
    texts = {}
    for key in TEXT_KEYS:
        text = _texts(data.get(key))
        if not text or len(text) < MIN_TEXT:
            raise ValueError(f'{where} "{key}" must be a non-empty description')
        texts[key] = text
    experiment = data.get("experiment")
    if not isinstance(experiment, dict):
        raise ValueError(f'{where} "experiment" must be an object {{{", ".join(EXPERIMENT_KEYS)}}}')
    trial = {}
    for key in EXPERIMENT_KEYS:
        text = _texts(experiment.get(key))
        if not text:
            raise ValueError(f'{where} "experiment" needs "{key}" (the abandonment rule is required)')
        trial[key] = text
    return {"version": PLAN_VERSION, "selected": selected, "families": families,
            "considered": [rows[f] for f in FAMILIES], "requirements": needed, "construction": texts["construction"],
            "decisions": [d.strip() for d in decisions], "moves": clean_moves, "separable": separable,
            "coupling": coupling, "recovery": texts["recovery"], "stopping": texts["stopping"],
            "resources": texts["resources"], "experiment": trial}


def valid(plan) -> bool:
    """A stored plan this code can use (anything else, a hand-edited or legacy record, counts as no plan)."""
    return isinstance(plan, dict) and plan.get("selected") in FAMILIES and isinstance(plan.get("families"), list)


def plan_digest(plan: dict) -> str:
    """Full SHA-256 of a plan's canonical JSON."""
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan_for(formulation, method: str | None) -> dict:
    """The plan of `method` (by name) in `formulation`; {} when it has none."""
    for m in getattr(formulation, "methods", None) or []:
        if m.name == method:
            plan = getattr(m, "strategy", None)
            return dict(plan) if valid(plan) else {}
    return {}


def primary(formulation):
    """The best-ranked method of `formulation` with a usable plan, or None."""
    ranked = sorted(getattr(formulation, "methods", None) or [], key=lambda m: m.rank)
    return next((m for m in ranked if valid(getattr(m, "strategy", None))), None)


def requirement_texts(formulation, plan: dict) -> dict[str, str]:
    """Requirement id -> "[kind] text" for every id the plan names (so a rendering is self-contained)."""
    named = set(plan.get("requirements") or []) | set(plan.get("separable") or []) | set(plan.get("coupling") or [])
    return {r.id: f"[{r.kind}] {r.text}" for r in getattr(formulation, "requirements", None) or [] if r.id in named}


# ------------------------------------------------------------------------------------------ edit boundaries

START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"
# Top-level definitions whose name says they validate or recompute the objective: the safety of every kept answer
# depends on them, so they belong outside the evolvable blocks (CONTRACTS.md, generated solver contract).
GUARDED = re.compile(r"(^|_)(validate|validation|valid|verify|verifier|objective|recompute)(_|$)", re.IGNORECASE)


def _blocks(code: str) -> tuple[list[tuple[int, int]], str]:
    spans, start, error = [], None, ""
    for number, line in enumerate(code.splitlines(), 1):
        text = line.strip()
        if text.startswith(START):
            if start is not None:
                return spans, f"line {number}: EVOLVE-BLOCK-START inside an open block"
            start = number
        elif text.startswith(END):
            if start is None:
                return spans, f"line {number}: EVOLVE-BLOCK-END without a START"
            spans.append((start, number))
            start = None
    if start is not None:
        error = "an EVOLVE-BLOCK-START has no END"
    return spans, error


def boundaries(code: str) -> dict:
    """Safe edit boundaries of a solver body (plan task 10): {"safe", "blocks", "problems"}. Safe when it parses and has
    well-formed EVOLVE-BLOCKs (at least one) such that:
      - each block lies between top-level statements or inside ONE top-level statement (never across two);
      - the monotonic start clock (a module-level `NAME = time.monotonic()` or perf_counter) is outside every block;
      - `solve` is a top-level function outside every block, and a block inside it encloses none of its `return`
        statements (the input it reads and the output it returns stay fixed);
      - no top-level definition named for validation or objective recomputation (GUARDED) is inside a block or
        contains one.
    Static and conservative: a parent without safe boundaries stays a control (no plan reaches its search) and a
    migration is a separately reviewed child; a generated solve.py is never edited."""
    problems: list[str] = []
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError) as error:
        return {"safe": False, "blocks": 0, "problems": [f"does not parse: {type(error).__name__}"]}
    spans, error = _blocks(code)
    if error:
        problems.append(f"malformed EVOLVE-BLOCK markers: {error}")
    if not spans:
        problems.append("no EVOLVE-BLOCK: nothing can change without touching parsing, validation or output")

    lines = (code or "").splitlines()
    starts = [n.lineno for n in tree.body]

    def holder(line: int):
        """The top-level statement a marker line belongs to: the one whose lines contain it, else for an INDENTED
        marker the last one starting before it (a marker after a function's last statement is still in its body);
        None for a marker at column 0 between statements."""
        within = next((n for n in tree.body if n.lineno <= line <= (n.end_lineno or n.lineno)), None)
        if within is not None:
            return within
        text = lines[line - 1] if 0 < line <= len(lines) else ""
        if not text[:1].isspace():
            return None
        before = [n for n, first in zip(tree.body, starts) if first < line]
        return before[-1] if before else None

    def inside(node) -> bool:
        return any(a < node.lineno and (node.end_lineno or node.lineno) < b for a, b in spans)

    def holds(node) -> list[tuple[int, int]]:
        return [(a, b) for a, b in spans if holder(a) is node]

    for a, b in spans:
        if holder(a) is not holder(b):
            problems.append(f"lines {a}-{b}: an EVOLVE-BLOCK crosses a top-level statement boundary")
    clock, solve = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and clock is None and isinstance(node.value, ast.Call) \
                and isinstance(node.value.func, ast.Attribute) and node.value.func.attr in ("monotonic", "perf_counter"):
            clock = node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "solve":
                solve = node
            elif GUARDED.search(node.name) and (inside(node) or holds(node)):
                problems.append(f"`{node.name}` (validation or objective recomputation) is inside an EVOLVE-BLOCK")
    if clock is None:
        problems.append("no module-level monotonic start clock")
    elif inside(clock):
        problems.append("the start clock is inside an EVOLVE-BLOCK")
    if solve is None:
        problems.append("no top-level solve()")
    elif inside(solve):
        problems.append("solve() (input parsing and the returned output) is inside an EVOLVE-BLOCK")
    else:
        returns = [n.lineno for n in ast.walk(solve) if isinstance(n, ast.Return)]
        caught = sorted({r for r in returns for a, b in holds(solve) if a < r < b})
        if caught:
            problems.append(f"solve() returns inside an EVOLVE-BLOCK (line {caught[0]}): its output is editable")
    return {"safe": not problems, "blocks": len(spans), "problems": problems}


# ----------------------------------------------------------------------------------------------- selection


def select(parent, formulations, source, *, why_none: str = "", labels=None) -> dict:
    """What a search from `parent` follows (enabled runs only). The plan of the parent's method in the first of
    `formulations` that has one (the line's formulation first, then the track's reviewed one), else the PRIMARY plan
    (the best-ranked method with a plan) of the first formulation that has any: a compatible pinned parent whose own
    formulation predates plans gets the track's plan. The variant is the plan's selected family, or CONTROL (no plan, a
    family disabled in this run, or a parent without safe edit boundaries; `why` says which). Record fields: version,
    variant, selected, plan, plan_sha256, method, source, requirements (id -> text), parent, boundaries, why. `labels`:
    a name per formulation for "source" (e.g. the line's own, the track's reviewed one)."""
    values = settings(source) if not (isinstance(source, dict) and set(DEFAULTS) <= set(source)) else source
    record = {"version": PLAN_VERSION, "variant": CONTROL, "selected": None, "plan": {}, "plan_sha256": None,
              "method": getattr(parent, "method", None), "source": None, "requirements": {},
              "parent": getattr(parent, "id", None), "boundaries": boundaries(getattr(parent, "solver", "") or ""),
              "why": ""}
    found = None
    names = list(labels or [])
    usable = [(f, f" ({names[k]})" if k < len(names) and names[k] else "")
              for k, f in enumerate(formulations or []) if f is not None]
    for f, label in usable:
        plan = plan_for(f, record["method"])
        if plan:
            found = (plan, f, f"the plan of method {record['method']!r} in formulation v{f.version}{label}")
            break
    if found is None:
        for f, label in usable:
            m = primary(f)
            if m is not None:
                found = (dict(m.strategy), f, f"the primary plan (method {m.name!r}, rank {m.rank}) of formulation "
                                              f"v{f.version}{label}: the parent's method {record['method']!r} has none")
                break
    if found is None:
        record["why"] = why_none or "no strategy plan for this parent (a formulation without plans): the control search"
        return record
    plan, formulation, where = found
    record.update(plan=plan, plan_sha256=plan_digest(plan), selected=plan["selected"], source=where,
                  requirements=requirement_texts(formulation, plan))
    if not record["boundaries"]["safe"]:
        record["why"] = ("the parent has no safe edit boundaries (" + "; ".join(record["boundaries"]["problems"][:4])
                         + "): it stays a control; a migration is a separately reviewed child (A2, then C2)")
        return record
    if plan["selected"] not in allowed(values):
        record["why"] = f"the plan selects {plan['selected']!r}, which [strategy] disables in this run: the control search"
        return record
    record["variant"] = plan["selected"]
    record["why"] = f"{where}: selected {plan['selected']!r}"
    return record


def job_record(selection: dict, *, seed: int, phases: list[str], parent: str | None = None) -> dict:
    """The A3/A4 job's "strategy" field: the actual variant, configuration, parent (the job's own seed program: a
    restart starts from an evolved child) and seed; "line_parent" is the parent the plan was selected for."""
    return {"variant": selection.get("variant", CONTROL), "parent": parent or selection.get("parent"),
            "line_parent": selection.get("parent"), "seed": int(seed),
            "configuration": {"selected": selection.get("selected"), "plan_sha256": selection.get("plan_sha256"),
                              "method": selection.get("method"), "source": selection.get("source"),
                              "phases": list(phases), "safe": bool((selection.get("boundaries") or {}).get("safe"))},
            "why": selection.get("why", "")}


def candidate_plan(candidate, formulation) -> tuple[dict, dict]:
    """(plan, requirement texts) of a candidate under review: the plan its search used (metrics["strategy"]: an A3
    child records it), else its method's plan in `formulation`. ({}, {}) without one."""
    record = (getattr(candidate, "metrics", None) or {}).get("strategy")
    if isinstance(record, dict) and valid(record.get("plan")):
        return dict(record["plan"]), dict(record.get("requirements") or {})
    plan = plan_for(formulation, getattr(candidate, "method", None)) if formulation is not None else {}
    return plan, requirement_texts(formulation, plan) if plan else {}


# ----------------------------------------------------------------------------------------------- rendering


def _named(ids: list[str], texts: dict[str, str]) -> str:
    if not ids:
        return "(none)"
    return "; ".join(f"{i} {texts[i]}" if i in texts else i for i in ids)


def render(plan: dict, texts: dict[str, str] | None = None) -> str:
    """The full plan as prompt text (requirement ids with their text where known)."""
    texts = texts or {}
    trial = plan.get("experiment") or {}
    lines = [f"Selected strategy: {plan.get('selected')} (applicable, best first: {', '.join(plan.get('families') or [])})",
             "Families considered:"]
    lines += [f"- {c['family']}: {'fits' if c.get('fits') else 'skipped'}: {c.get('why')}"
              for c in plan.get("considered") or []]
    lines += [f"Requirements the search keeps satisfied: {_named(plan.get('requirements') or [], texts)}",
              f"Feasible construction: {plan.get('construction')}",
              "Editable decisions: " + "; ".join(plan.get("decisions") or []),
              "Moves (evaluation cost): " + ("; ".join(f"{m['name']} ({m['cost']})" for m in plan.get("moves") or [])
                                              or "(none)"),
              f"Separable constraints: {_named(plan.get('separable') or [], texts)}",
              f"Coupling constraints: {_named(plan.get('coupling') or [], texts)}",
              f"Recovery: {plan.get('recovery')}", f"Stopping: {plan.get('stopping')}",
              f"Resources: {plan.get('resources')}",
              f"Experiment: hypothesis {trial.get('hypothesis')}; baseline {trial.get('baseline')}; measure "
              f"{trial.get('measure')}; abandon when {trial.get('abandon')}"]
    return "\n".join(lines)


def summary(plan: dict) -> str:
    """One line: the selected family, the coupling constraints and the plan digest prefix."""
    if not valid(plan):
        return "no plan"
    return (f"{plan['selected']} (families {', '.join(plan['families'])}; coupling "
            f"{', '.join(plan.get('coupling') or []) or 'none'}; plan {plan_digest(plan)[:12]})")


# ------------------------------------------------------------------------------- model-facing templates

STRATEGY_FORMAT = """STRATEGY PLAN (the team's strategy experiments are on). Give the rank-1 method, and any other method \
you can, a key "strategy":
{"selected": "the strategy family its search follows, one of {allowed}",
 "families": ["the families that apply, best first; the selected one included"],
 "considered": [{"family": "constructive", "fits": true, "why": "why it fits this problem's structure, the evidence \
and the time available, or why it was skipped"}, ... one entry for EACH of constructive, exact, local-search, alns, \
decomposition, hybrid],
 "requirements": ["every requirement id the search must keep satisfied"],
 "construction": "the feasible construction the search starts from, honouring every constraint requirement",
 "decisions": ["an editable decision: what a move or a subproblem may change"],
 "moves": [{"name": "a move or neighbourhood (a removal or repair operator, swap, reroute, ...)", "cost": "its \
evaluation cost (incremental check and objective change) as a function of the instance's dimensions"}],
 "separable": ["constraint requirement ids that decompose by entity, checked locally by a move or subproblem"],
 "coupling": ["constraint requirement ids that link entities (shared capacity, agreement across scenarios, \
cover exactly once): the candidates for pricing"],
 "recovery": "how an infeasible partial or relaxed solution is repaired into a fully validated answer, and what is kept \
when recovery fails",
 "stopping": "stopping criteria: the deadline, stagnation, an exhausted neighbourhood",
 "resources": "time per move or subproblem and memory at the largest expected instance; what shrinks when time is short",
 "experiment": {"hypothesis": "...", "baseline": "the unchanged parent under the same time limit", "measure": "the \
success measure", "abandon": "the rule for abandoning the strategy and keeping the baseline"}}
Families: constructive (a construction only), exact (a MIP or CP-SAT model solved within the limit), local-search \
(fixed neighbourhoods), alns (adaptive large neighbourhood search: removal and repair operators with adaptive \
weights), decomposition (price the coupling constraints, solve subproblems, recover a feasible answer), hybrid \
(price-guided ALNS). Choose from the structure (separable versus coupling constraints, move costs at the largest \
sizes), the evidence (public instance structure, earlier failures) and the time available ({time}). A plan adds a \
search strategy to a method: keep the strong existing methods in the list. Families outside {allowed} are disabled \
in this run: list them as skipped.
Strategy rules checked automatically: "selected" is in "families" and one of {allowed}; "considered" explains each of \
the six families once and every family in "families" fits; requirement ids exist; "separable" and "coupling" name \
constraint requirements and do not overlap; local-search, alns and hybrid name at least one move; decomposition and \
hybrid name at least one coupling constraint; the experiment states hypothesis, baseline, measure and abandon."""

A2_RULES = """Rules for this strategy (a standalone solver):
- Write the strategy in this module with the standard library and the allowed packages only: never import fora or an \
ALNS or metaheuristic package.
- Keep `_START = time.monotonic()`, input parsing, the complete validation of every hard requirement, the objective \
recomputation and the returned output OUTSIDE the EVOLVE-BLOCKs; put the strategy's tunable parts (operators and their \
weights, neighbourhood sizes, acceptance, update interval, restarts, prices and step sizes) INSIDE them.
- Keep the current search state, the best partial repair and the best fully validated answer apart: a trial works on \
a copy and replaces the kept answer only after full validation and objective recomputation; never mutate the kept \
answer during a trial.
- Keep `solve(instance, time_limit_s)`. A strategy that draws random numbers may add ONE optional keyword parameter \
`seed` with a default (`def solve(instance, time_limit_s, seed=0)`) and seed every generator from it: the released \
program calls solve(instance, limit); evaluation reruns pass seed=.
- Bound every move, copy, subproblem and restart by the time left; the deadline and feasibility-first rules apply \
unchanged."""

A3_RULES = """Use the plan at this level: implement or improve its moves, operator choice, acceptance and stopping inside \
the blocks, and keep its recovery so that every kept answer is fully validated. The start clock, input parsing, \
validation, objective recomputation and output stay outside the blocks; solve(instance, time_limit_s) keeps its \
signature (an optional seed= keyword may stay). Follow the experiment's abandonment rule: when the strategy cannot beat \
the parent under the same limits, keep the parent's method and improve it instead."""

A4_RULES = """A price, a relaxation or a decomposition from this plan is guidance only: every cut you return must still \
be valid for every integer-feasible solution of the exported model, and nothing here licenses pruning or an optimality \
claim."""

A5_PLANS = """Check each plan with the model: its requirement ids exist and "separable" and "coupling" classify the \
constraint requirements correctly; the construction honours every constraint requirement; the recovery returns to a \
fully validated answer; "considered" explains each family. A plan defect belongs to A1; method choice and speed stay \
outside your verdict."""

A5_CANDIDATE = """Check that the code keeps the strategy's safety rules: the start clock, input parsing, the complete \
validation, the objective recomputation and the output outside the EVOLVE-BLOCKs; the kept answer replaced only after \
full validation; a seed only as an optional keyword of solve. A violation is a defect of the code's author."""

TEMPLATES = {"a1": STRATEGY_FORMAT, "a2": A2_RULES, "a3": A3_RULES, "a4": A4_RULES, "a5_plans": A5_PLANS,
             "a5_candidate": A5_CANDIDATE,
             **_alns.TEMPLATES}  # plan task 11: the ALNS contract, reward rules, layout and development tail
# Plan task 12: the decomposition path's model-facing templates (A4's proposal, A2's integration rules, A5's C4 task)
# are bound by the same digests.
TEMPLATES.update({f"relaxation_{name}": text for name, text in relaxation.TEMPLATES.items()})
# Plan task 13: the hybrid's model-facing templates (A2's unpriced build note and integration rules, A3's pricing rules,
# A4's note, A5's C3 check) are bound likewise.
TEMPLATES.update({f"hybrid_{name}": text for name, text in _hybrid.TEMPLATES.items()})


def templates() -> dict[str, str]:
    """Full SHA-256 of every model-facing strategy template, plus the family list (what a frozen protocol binds)."""
    out = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in sorted(TEMPLATES.items())}
    out["families"] = hashlib.sha256(json.dumps(
        {"families": FAMILIES, "control": CONTROL_FAMILIES, "experiments": EXPERIMENTS}, sort_keys=True).encode()
    ).hexdigest()
    return out


def a1_section(values: dict, time_text: str) -> str:
    families = ", ".join(allowed(values))
    return STRATEGY_FORMAT.replace("{allowed}", "{" + families + "}").replace("{time}", time_text)


def a2_section(method) -> tuple[str, str]:
    """(plan section, rules) for A2's prompt about `method`; ("", "") without a plan."""
    plan = getattr(method, "strategy", None)
    if not valid(plan):
        return "", ""
    return (f"## Strategy plan for this method (A1; selected strategy: {plan['selected']}; plan "
            f"{plan_digest(plan)[:12]})\n{render(plan)}", A2_RULES)


def a3_section(selection: dict | None) -> str:
    """A3's strategy section for the "components" and "strategy" levels; "" for a control search."""
    if not selection or selection.get("variant", CONTROL) == CONTROL or not valid(selection.get("plan")):
        return ""
    return ("# Strategy plan (A1's selected strategy for this parent, in full: the formulation above may be clipped)\n"
            f"Variant {selection['variant']}; plan {str(selection.get('plan_sha256'))[:12]}; {selection.get('source')}\n"
            + render(selection["plan"], selection.get("requirements")) + "\n" + A3_RULES + "\n\n")


def a4_section(selection: dict | None) -> str:
    """A4's view of the plan: coupling, separable constraints and recovery (guidance); "" for a control search."""
    if not selection or selection.get("variant", CONTROL) == CONTROL or not valid(selection.get("plan")):
        return ""
    plan, texts = selection["plan"], selection.get("requirements") or {}
    return ("# Strategy plan (A1): coupling and separable constraints, recovery (guidance only)\n"
            f"Selected strategy: {plan['selected']} (plan {str(selection.get('plan_sha256'))[:12]})\n"
            f"Coupling constraints: {_named(plan.get('coupling') or [], texts)}\n"
            f"Separable constraints: {_named(plan.get('separable') or [], texts)}\n"
            f"Recovery: {plan.get('recovery')}\n" + A4_RULES + "\n\n")


def plans_section(formulation) -> str:
    """A5's C0 section: every method's plan; "" when no method has one."""
    parts = []
    for m in sorted(getattr(formulation, "methods", None) or [], key=lambda m: m.rank):
        if valid(getattr(m, "strategy", None)):
            parts.append(f"## Method {m.name} (rank {m.rank}); plan {plan_digest(m.strategy)[:12]}\n"
                         + render(m.strategy, requirement_texts(formulation, m.strategy)))
    if not parts:
        return ""
    return "# Strategy plans (A1; part of the formulation under review)\n" + "\n\n".join(parts) + "\n" + A5_PLANS


def a5_section(candidate, formulation) -> str:
    """A5's C1-C4 section: the plan the candidate follows; "" without one."""
    plan, texts = candidate_plan(candidate, formulation)
    if not plan:
        return ""
    record = (getattr(candidate, "metrics", None) or {}).get("strategy") or {}
    variant = record.get("variant") or plan["selected"]
    return (f"# Strategy plan of the candidate (variant {variant}; plan {plan_digest(plan)[:12]})\n"
            + render(plan, texts) + "\n" + A5_CANDIDATE)


def time_text(problem, source) -> str:
    """The time available, for A1's choice: the instance limits and the search budgets of the settings."""
    limits = sorted({int(c.time_limit) for c in getattr(problem, "public", ()) or ()})
    budget = getattr(source, "budget", None) or {}
    paired = getattr(source, "paired", None) or {}
    parts = [f"instance time limits {limits or 'unknown'} s, internal deadline max(0.5 x limit, 0.9 x limit - 1 s)"]
    if budget.get("compute_minutes") is not None:
        parts.append(f"about {budget['compute_minutes']} minutes of development per problem")
    if paired.get("search_min_minutes") is not None:
        parts.append(f"at least {paired['search_min_minutes']} minutes of A3/A4 search per starting point in a paired run")
    return "; ".join(parts)


# ------------------------------------------------------------------------------------------------ protocol

DISABLED = {
    "control": "every [strategy] switch off: the current behaviour, unchanged",
    "a1": "not asked for a strategy plan; a plan in its reply is ignored",
    "a2": "no plan section in its prompts; candidates record no strategy",
    "a3": "no plan section in its phases and no \"strategy\" field in its job",
    "a4": "no plan section in its prompts",
    "a5": "no plan section in its reviews",
    "selection": "unchanged: development comparison, nomination and the common comparison ignore strategies",
    "state": "nothing recorded (no \"strategy\" entry in state.json)",
    "alns": "no ALNS contract or layout gaps (A2), no reward rules (A3), no development diagnostics in any evaluation",
    "hybrid": "no hybrid build note, integration, pricing rules or variant HR, and no development ablation; the work "
              "plan and every nomination reserve are unchanged",
}


def seed_schedule(values: dict) -> dict:
    """The seeds of the strategy experiments: the development variants' seeds (the five-variant ablation's repeat
    rounds, plan task 13: round 0 without a seed, then one round per seed) and the search seed rule."""
    return {"variant_seeds": [int(values["seed"]) + k for k in range(int(values["repeats"]))],
            "repeats": int(values["repeats"]),
            "search": "A3/A4 job seed = fora.evolve_run.search_seed(ctx, role) + 7919 x restart (per run folder and "
                      "role), recorded in job[\"strategy\"][\"seed\"] and each A3 candidate's metrics[\"strategy\"]",
            "solve": "a solver whose solve() takes the optional seed= keyword gets it only in evaluation reruns "
                     "(fora.engine.compose(seed=)); the released program passes none"}


def protocol_entry(source) -> dict:
    """The plain dict a frozen protocol binds under "strategy" (fora.paired.resolved_protocol): the effective settings,
    the allowed families, the budgets (existing roles and call limits), the template digests, the seed schedule and
    the disabled-mode behaviour. Never raises: malformed settings are recorded under "invalid" (the run start refuses
    them)."""
    try:
        values = settings(source)
        invalid = None
    except StrategyError as error:
        values, invalid = dict(DEFAULTS), str(error)
    entry = {"version": PLAN_VERSION, "settings": dict(values), "enabled": on(values) and invalid is None,
             "families": {"all": list(FAMILIES), "control": list(CONTROL_FAMILIES),
                          "allowed": list(allowed(values)) if invalid is None else list(CONTROL_FAMILIES)},
             "budgets": {"roles": ["a1", "a2", "a3", "a4", "a5"], "new_roles": [], "extra_calls": 0,
                         "calls": "the existing [budget] call limits: strategy work is charged to the role doing it",
                         "repeats": int(values["repeats"])},
             "templates": templates(), "seeds": seed_schedule(values), "disabled": dict(DISABLED)}
    if invalid is not None:
        entry["invalid"] = invalid
        entry["raw"] = _section(source)
    return entry
