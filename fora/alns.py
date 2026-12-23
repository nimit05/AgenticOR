"""Feasibility-first adaptive large neighbourhood search (implementation plan task 11). Standard library only: imported
by the framework (Python 3.14) and by the OpenEvolve evaluator (fora.evolve_eval, Python 3.12).

The framework writes no solver code: every line of an ALNS solver comes from a recorded A2 or A3 reply. This module is
the framework's side of the alns variant (a method whose strategy plan selects "alns" while [strategy] alns is on):

  A2   A2_CONTRACT, the ALNS contract (plan task 11 points 1-3 and 5) and the layout A3 needs, added after the strategy
       rules of build, repair and feasibility-repair prompts (a2_section); layout gaps (gaps) go back to A2 like the
       other contract gaps while its repair budget allows.
  A3   A3_EVOLUTION, the reward rules (point 4), in every level of an alns search (a3_section), and job["strategy"]
       ["alns"] (job_section): the parent's layout, the equal-weight control and the development diagnostics switch;
       the evaluator refuses a child that breaks a valid parent layout (rejected), like unsafe code.
  dev  development diagnostics: develop(source) appends DEVELOPMENT_TAIL to a COMPOSED program. After solve() returned
       and the answer was written, the tail prints the solver's module-level ALNS_STATS as one stdout line
       `FORA_ALNS_STATS <json>`; diagnostics_of reads it back from the run's log tail and collect() turns a report into
       per-case and summary diagnostics (time to the first feasible answer apart from the improvement after it, moves
       by operator). Only the development evaluator calls develop() (fora.evolve_eval for an alns A3 job, and
       fora.ablation): a released, C5-replayed or packaged program is engine.compose(body) with the fixed loader,
       which never reads ALNS_STATS. The body itself prints nothing and reads no environment: ALNS_STATS is the
       adaptive mechanism's own memory (the rewards need attempts, outcomes and seconds per operator), so the
       submitted bytes neither contain the reporting nor depend on it (the tail runs after the answer is written).
  cmp  configured(source, overrides): a development program whose ALNS_CONFIG is updated before solve() runs, e.g.
       {"adaptive": False} for the same operators with fixed weights (fora.ablation.adaptive_vs_fixed).

The layout (A2_CONTRACT, checked by layout): a module-level dict literal ALNS_CONFIG inside an EVOLVE-BLOCK with
CONFIG_KEYS; a module-level ALNS_STATS outside every block that solve() resets and fills (STAT_KEYS; per operator
OPERATOR_KEYS); solve(instance, time_limit_s, seed=0); no printing; the start clock, input parsing, construction,
incremental checks, complete validator, objective recomputation, main loop, saved answer and output outside the blocks.
"""

from __future__ import annotations

import ast
import json
import math

from fora import engine

VERSION = 1
VARIANTS = ("alns",)  # strategy variants that follow this contract (plan task 13 may add "hybrid")
CONFIG, STATS = "ALNS_CONFIG", "ALNS_STATS"
CONFIG_KEYS = ("adaptive", "weights", "floor", "reaction", "decay", "segment", "remove", "acceptance", "restart")
STAT_KEYS = ("operators", "first_feasible_s", "first_objective", "best_objective", "last_improvement_s", "moves",
             "restarts", "drift")
OPERATOR_KEYS = ("attempted", "accepted", "repaired", "improving", "seconds")
EVOLVABLE = ("operator choice", "weights", "neighbourhood size", "acceptance", "update interval", "restart policy")
MARK = "FORA_ALNS_STATS"  # the development tail's stdout line; a solver body may not contain it
STATS_CHARS = 3200  # the line fits in the engine's log tail (engine.LOG_TAIL) with room for other output
START, END = "# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-END"


# ------------------------------------------------------------------------------------------------ templates

A2_CONTRACT = """ALNS CONTRACT (this method's strategy is alns: a feasibility-first adaptive large neighbourhood search. \
The solver contract above applies in full; these points add to it.)
A. State and checks. Keep an internal search state of the decisions with FAST INCREMENTAL CHECKS of a move (only the \
changed part: the objective change and the constraints it can break) and ONE COMPLETE VALIDATOR of every hard \
requirement on a whole answer. Keep three states apart: the CURRENT search state (moves change it), the BEST PARTIAL \
repair (the fewest missing mandatory decisions, then violations, found so far) and the SAVED answer (the best fully \
validated one: what solve() returns). A trial works on a copy (or an undo log) of the current state; never mutate the \
saved answer during a trial.
B. Feasibility first. Until the first fully validated answer exists, minimize infeasibility: missing mandatory \
decisions first, then violated constraints. Use the removal operators that are meaningful for the problem: related \
(similar or nearby decisions), random, high-cost (largest contribution to cost or violation) and bottleneck (on the \
most loaded or most violated resource); and the repair operators: greedy insertion, regret insertion, ejection \
(insert by removing a blocking decision, reinserted next) and a time-bounded exact repair of a small neighbourhood when \
a model fits the time left. Remove and reinsert LINKED decisions together (a pickup with its delivery, every leg of one \
duty, every scenario copy of one first-stage decision): no operator leaves half of a linked group. Keep an escape path \
from a poor construction: when infeasibility stops falling, restart from the best partial repair with a larger \
neighbourhood or another construction.
C. After the first feasible answer, optimize the statement's objective in its direction. Move the current state by a \
configurable acceptance rule (ALNS_CONFIG["acceptance"]: only improving, threshold or record-to-record, simulated \
annealing, ...) with bounded diversification. Replace the saved answer only on an improvement that the complete \
validator accepts and whose objective is recomputed from the decisions. Recompute the exact objective and every \
constraint of the current state periodically (a fixed interval outside the blocks) and before returning; when an \
incremental estimate drifts from the recomputation, discard the estimate, continue from the recomputed state and count \
it in ALNS_STATS["drift"]: a drifted estimate never makes an answer the saved one.
D. Budget. Bound every local model (a solver time limit from the time left), copy and restart by the time left before \
the contract deadline; shrink an expensive neighbourhood, or abandon its operator for the rest of the run, without \
losing the saved answer. Every general limit stays: the deadline from _START, writing the answer and exiting after it, \
2 threads, 4 GB, the 16 MiB answer. Print nothing (not even a progress line): development diagnostics are read from \
ALNS_STATS by the development harness after solve() returns, never by the submitted program.
E. Layout (checked automatically; A3 evolves the adaptive part):
- Inside an EVOLVE-BLOCK, a module-level dict literal ALNS_CONFIG with the keys "adaptive": true (false keeps the \
initial weights fixed: the framework's fixed-weight comparison sets it), "weights": {"<operator name>": 1.0, ...} for \
EVERY removal and repair operator, all EQUAL (the equal-weight control A3 starts from), "floor" (the exploration \
floor: each operator's minimum share of the selection probability), "reaction" (weight update factor, 0..1), "decay" \
(discount of stale rewards per update, 0..1), "segment" (the update interval, in moves), "remove" ([smallest, largest] \
share of the removable decisions in one move), "acceptance" ({"rule": ..., and its parameters}) and "restart" (moves \
without improvement before a restart from the saved answer; 0 never). solve() reads ALNS_CONFIG when it starts, \
never a copy taken at import.
- Inside EVOLVE-BLOCKs too: the operator choice (a roulette over the weights with the floor), the rewards and the \
weight update, the neighbourhood size, the acceptance rule, the restart policy and the removal and repair operators.
- Outside every block: _START, input parsing, the construction, the incremental checks, the complete validator, the \
objective recomputation, the main loop that keeps the three states and replaces the saved answer, the drift check, \
the output, and a module-level `ALNS_STATS = {}` that solve() clears at its start and fills: ALNS_STATS["operators"] \
[name] = {"attempted", "accepted", "repaired", "improving": move counts, "seconds": time spent in the operator}, \
"first_feasible_s" (seconds from _START to the first validated answer; null before), "first_objective" (its \
objective), "best_objective", "last_improvement_s", "moves", "restarts", "drift". The weights and the statistics \
start again from ALNS_CONFIG at every solve() call (per instance).
- `def solve(instance, time_limit_s, seed=0)`: seed every random generator from seed."""

A3_EVOLUTION = """# Adaptive large neighbourhood search (variant alns): what you evolve and how operators are rewarded
Evolve only inside the EVOLVE-BLOCKs: ALNS_CONFIG (weights, floor, reaction, decay, segment, remove, acceptance, \
restart) and the code of the operator choice, the rewards and weight update, the neighbourhood size, the acceptance \
rule, the update interval, the restart policy and the removal and repair operators. The construction, the incremental \
checks, the complete validator, the objective recomputation, the drift check, the saved answer, ALNS_STATS and the \
output are fixed outside the blocks. A2's build is the equal-weight control (every operator starts with the same \
weight): keep other initial weights only when the fitness confirms them. Reward rules:
- Before the first feasible answer, reward an operator for feasibility progress: fewer missing mandatory decisions, \
then fewer violations, per second it used.
- After it, reward direction-correct improvement per unit time: the objective change of the current state and, above \
all, of the saved answer in the problem's direction (a decrease when minimizing, an increase when maximizing), divided \
by the operator's seconds; a worsening move earns nothing and no weight becomes negative.
- Keep an exploration floor (each operator keeps at least "floor" of the selection probability), discount stale \
rewards (scores decay by "decay" at every update, every "segment" moves) and reset the weights from ALNS_CONFIG at the \
start of every instance: nothing carries over between solve() calls.
The layout is checked before a change runs: a change that removes ALNS_CONFIG or one of its keys, sets the floor to \
0 or prints anything is rejected. The artifact "alns" reports, per training case, each operator's attempted, \
accepted, repaired and improving moves and seconds, and the time to the first feasible answer apart from the \
improvement after it: drop or repair operators that never help, and tune the rewards with it. The fitness is \
unchanged (the official score of the answers).

"""

# What a frozen protocol binds of this module (fora.strategy.templates): the model-facing texts, the layout and the
# development tail that diagnosed runs execute.
LAYOUT = {"config": CONFIG, "stats": STATS, "config_keys": list(CONFIG_KEYS), "stat_keys": list(STAT_KEYS),
          "operator_keys": list(OPERATOR_KEYS), "mark": MARK, "variants": list(VARIANTS)}


# ------------------------------------------------------------------------------------------- variant checks


def applies(selection_or_variant) -> bool:
    """A search (a strategy selection or its variant name) that follows the ALNS contract."""
    variant = selection_or_variant.get("variant") if isinstance(selection_or_variant, dict) else selection_or_variant
    return variant in VARIANTS


def method_applies(method, values: dict) -> bool:
    """A2 builds `method` as an ALNS solver: its plan selects an ALNS variant and [strategy] alns is on (`values`: the
    effective settings, fora.strategy.settings)."""
    plan = getattr(method, "strategy", None)
    return isinstance(plan, dict) and plan.get("selected") in VARIANTS and bool((values or {}).get("alns"))


# ------------------------------------------------------------------------------------------------ the layout


def _spans(code: str) -> list[tuple[int, int]]:
    spans, start = [], None
    for number, line in enumerate(code.splitlines(), 1):
        text = line.strip()
        if text.startswith(START) and start is None:
            start = number
        elif text.startswith(END) and start is not None:
            spans.append((start, number))
            start = None
    return spans


def _assigned(node: ast.stmt, name: str) -> bool:
    if isinstance(node, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
    if isinstance(node, ast.AnnAssign):
        return isinstance(node.target, ast.Name) and node.target.id == name and node.value is not None
    return False


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _config_problems(config: dict) -> list[str]:
    problems = []
    missing = [k for k in CONFIG_KEYS if k not in config]
    if missing:
        problems.append(f"{CONFIG} misses the key(s) {missing}")
    if "adaptive" in config and not isinstance(config["adaptive"], bool):
        problems.append(f'{CONFIG}["adaptive"] must be true or false')
    weights = config.get("weights")
    if "weights" in config and (not isinstance(weights, dict) or not weights
                                or not all(isinstance(k, str) and _number(v) and v > 0 for k, v in weights.items())):
        problems.append(f'{CONFIG}["weights"] must map every operator name to a positive number')
    if "floor" in config and not (_number(config["floor"]) and 0.0 < config["floor"] < 1.0):
        problems.append(f'{CONFIG}["floor"] (the exploration floor) must be a number in (0, 1)')
    for key in ("reaction", "decay"):
        if key in config and not (_number(config[key]) and 0.0 <= config[key] <= 1.0):
            problems.append(f'{CONFIG}["{key}"] must be a number in [0, 1]')
    if "segment" in config and not (isinstance(config["segment"], int) and not isinstance(config["segment"], bool)
                                    and config["segment"] >= 1):
        problems.append(f'{CONFIG}["segment"] must be an integer number of moves >= 1')
    remove = config.get("remove")
    if "remove" in config:
        pair = list(remove) if isinstance(remove, (list, tuple)) else [remove, remove]
        if len(pair) != 2 or not all(_number(v) for v in pair) or not (0 < pair[0] <= pair[1] <= 1):
            problems.append(f'{CONFIG}["remove"] must be [smallest, largest] shares with 0 < smallest <= largest <= 1')
    acceptance = config.get("acceptance")
    if "acceptance" in config and not (isinstance(acceptance, str) or
                                       (isinstance(acceptance, dict) and isinstance(acceptance.get("rule"), str))):
        problems.append(f'{CONFIG}["acceptance"] must name its rule ({{"rule": ..., parameters}})')
    if "restart" in config and not (isinstance(config["restart"], int) and not isinstance(config["restart"], bool)
                                    and config["restart"] >= 0):
        problems.append(f'{CONFIG}["restart"] must be an integer number of moves >= 0')
    return problems


def layout(code: str) -> dict:
    """The ALNS layout of a solver body (static): {"ok", "problems", "config", "operators", "control", "seeded",
    "blocks"}. ok when the body parses, a module-level dict literal ALNS_CONFIG with valid CONFIG_KEYS lies inside an
    EVOLVE-BLOCK, a module-level ALNS_STATS lies outside every block, solve() takes `seed`, nothing prints and the body
    does not contain MARK. "control": every initial weight is equal (the equal-weight control)."""
    out = {"ok": False, "problems": [], "config": None, "operators": [], "control": False, "seeded": False,
           "blocks": 0}
    try:
        tree = ast.parse(code or "")
    except (SyntaxError, ValueError) as error:
        out["problems"] = [f"the body does not parse: {type(error).__name__}"]
        return out
    spans = _spans(code or "")
    out["blocks"] = len(spans)

    def inside(node) -> bool:
        return any(a < node.lineno and (node.end_lineno or node.lineno) < b for a, b in spans)

    problems = out["problems"]
    configs = [n for n in tree.body if _assigned(n, CONFIG)]
    if not configs:
        problems.append(f"no module-level {CONFIG} dict (the evolvable ALNS parameters)")
    elif len(configs) > 1:
        problems.append(f"{CONFIG} is assigned {len(configs)} times at module level; assign it once")
    else:
        node = configs[0]
        if not inside(node):
            problems.append(f"{CONFIG} (line {node.lineno}) is outside every EVOLVE-BLOCK: A3 cannot evolve it")
        try:
            config = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
            config = None
        if not isinstance(config, dict):
            problems.append(f"{CONFIG} must be a dict literal (plain numbers, strings, lists and dicts)")
        else:
            out["config"] = config
            problems += _config_problems(config)
            weights = config.get("weights") if isinstance(config.get("weights"), dict) else {}
            out["operators"] = sorted(weights)
            values = [float(v) for v in weights.values() if _number(v)]
            out["control"] = bool(values) and len(values) == len(weights) and max(values) == min(values)
    stats = [n for n in tree.body if _assigned(n, STATS)]
    if not stats:
        problems.append(f"no module-level {STATS} (the per-operator statistics solve() fills)")
    elif any(inside(n) for n in stats):
        problems.append(f"{STATS} is inside an EVOLVE-BLOCK; keep it outside with the main loop")
    solve = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)
    if solve is not None:
        names = [a.arg for a in solve.args.args + solve.args.kwonlyargs]
        out["seeded"] = "seed" in names
    if not out["seeded"]:
        problems.append("solve() takes no `seed` (def solve(instance, time_limit_s, seed=0)): repeated seeds and "
                        "fixed-seed replay need it")
    prints = sorted({n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == "print"})
    if prints:
        problems.append(f"the body prints (line {prints[0]}): the submitted program prints nothing; the development "
                        f"harness reads {STATS} after solve() returns")
    if MARK in (code or ""):
        problems.append(f"the body contains {MARK}, the development harness's own marker")
    out["ok"] = not problems
    return out


def gaps(code: str) -> list[str]:
    """ALNS layout gaps of an A2 build (model-facing, like fora.agents.a2_static.contract_gaps): the layout problems,
    and initial weights that are not equal (A2 writes the equal-weight control)."""
    found = layout(code)
    out = [f"ALNS layout (contract point E): {p}." for p in found["problems"]]
    if found["config"] is not None and found["operators"] and not found["control"]:
        out.append(f'ALNS layout (contract point E): the initial {CONFIG}["weights"] must all be equal (the '
                   "equal-weight control A3 starts from).")
    return out


# ------------------------------------------------------------------------------------------- prompt sections


def a2_section(method, values: dict) -> str:
    """A2's ALNS contract for `method` ("" unless method_applies)."""
    return A2_CONTRACT if method_applies(method, values) else ""


def a3_section(selection: dict | None) -> str:
    """A3's ALNS rules for every level of an alns search; "" otherwise."""
    return A3_EVOLUTION if selection and applies(selection) else ""


def job_section(selection: dict | None, seed_program: str, phases: list[str]) -> dict | None:
    """job["strategy"]["alns"] of an alns A3 job (None otherwise): the development diagnostics switch the evaluator
    reads (fora.evolve_eval), the levels that got A3_EVOLUTION and the seed program's layout (its operators and whether
    its initial weights are the equal-weight control)."""
    if not (selection and applies(selection)):
        return None
    found = layout(seed_program)
    return {"version": VERSION, "diagnostics": True, "phases": list(phases), "evolvable": list(EVOLVABLE),
            "layout": {k: found[k] for k in ("ok", "problems", "operators", "control", "seeded")},
            "control": "equal initial weights" if found["control"] else "the parent's initial weights (not equal)"}


def _job_section(job: dict) -> dict | None:
    record = job.get("strategy")
    section = record.get("alns") if isinstance(record, dict) else None
    return section if isinstance(section, dict) else None


def wanted(job: dict) -> bool:
    """The evaluator runs this job's programs with the development tail (an alns A3 job only)."""
    section = _job_section(job)
    return section is not None and section.get("diagnostics") is True


def rejected(job: dict, code: str) -> str | None:
    """Why the evaluator refuses to run `code` in an alns A3 job: its seed program has a valid layout and `code` breaks
    it (a print inside a block, the exploration floor gone, a missing key, ...). A model-facing message, or None (also
    for every other job, and when the seed had no valid layout: a migrated control does not hold its children to one)."""
    section = _job_section(job)
    if section is None or not (section.get("layout") or {}).get("ok"):
        return None
    problems = layout(code)["problems"]
    if not problems:
        return None
    return ("Rejected before running: the change breaks the ALNS layout the parent kept (fix every point, inside the "
            "EVOLVE-BLOCKs):\n- " + "\n- ".join(problems))


# -------------------------------------------------------------------------------- development programs

# Appended inside the loader's `if __name__ == "__main__":` block, after _fora_main() wrote the answer. It never raises
# (a diagnostics failure must not change the run's status) and prints at most STATS_CHARS characters.
DEVELOPMENT_TAIL = f'''
    def _fora_alns_stats():
        """Development runs only (fora.alns.develop; never in a released program): print ALNS_STATS once."""
        try:
            import json
            import math

            def clean(value, depth=0):
                if value is None or isinstance(value, bool):
                    return value
                if isinstance(value, (int, float)):
                    return value if math.isfinite(value) else None
                if isinstance(value, str):
                    return value[:120]
                if hasattr(value, "tolist"):
                    return clean(value.tolist(), depth)
                if depth < 4 and isinstance(value, dict):
                    return {{str(k)[:80]: clean(v, depth + 1) for k, v in list(value.items())[:64]}}
                if depth < 4 and isinstance(value, (list, tuple)):
                    return [clean(v, depth + 1) for v in list(value)[:64]]
                return None

            stats = clean(globals().get("{STATS}"))
            if not isinstance(stats, dict):
                return
            text = json.dumps(stats, separators=(",", ":"))
            if len(text) > {STATS_CHARS}:
                operators = stats.get("operators") if isinstance(stats.get("operators"), dict) else {{}}
                busiest = sorted(operators, key=lambda k: -float((operators[k] or {{}}).get("attempted") or 0)
                                 if isinstance(operators[k], dict) else 0.0)[:16]
                stats = {{k: v for k, v in stats.items() if not isinstance(v, (dict, list))}}
                stats["operators"] = {{k: operators[k] for k in busiest}}
                stats["truncated"] = True
                text = json.dumps(stats, separators=(",", ":"))
                if len(text) > {STATS_CHARS}:
                    stats.pop("operators")
                    text = json.dumps(stats, separators=(",", ":"))[:{STATS_CHARS}]
            print("{MARK} " + text, flush=True)
        except Exception:
            pass

    _fora_alns_stats()
'''
_MAIN_CALL = "\n    _fora_main()\n"


def develop(source: str) -> str:
    """The development program of a composed source: the same bytes plus DEVELOPMENT_TAIL after the loader's call
    (fora.engine.LOADER, also after engine.seeded). Unchanged for a source without that call. Never released."""
    if not source.endswith(_MAIN_CALL) or source.endswith(DEVELOPMENT_TAIL):
        return source
    return source + DEVELOPMENT_TAIL


def _literal(value) -> bool:
    if value is None or isinstance(value, (bool, str)):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_literal(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _literal(v) for k, v in value.items())
    return False


def configured(source: str, overrides: dict | None) -> str:
    """A development program whose ALNS_CONFIG is updated with `overrides` before the loader calls solve(): one
    statement `ALNS_CONFIG.update({...})` between the body (and any A4 module) and the loader of a composed source.
    Unchanged for no overrides. Raises ValueError for overrides that are not plain literals or a source without the
    loader."""
    if not overrides:
        return source
    if not isinstance(overrides, dict) or not _literal(overrides):
        raise ValueError("ALNS_CONFIG overrides must be a dict of plain literals")
    head, guard, tail = source.rpartition(engine.MAIN_GUARD)
    if not guard:
        raise ValueError("not a composed program: no loader to place the override before")
    return head.rstrip("\n") + f"\n\n\n{CONFIG}.update({dict(overrides)!r})\n\n\n" + guard + tail


def equal_weights(code: str, value: float = 1.0) -> dict | None:
    """{"weights": every operator of the body's ALNS_CONFIG at `value`} (None without a readable ALNS_CONFIG)."""
    found = layout(code)
    return {"weights": {name: float(value) for name in found["operators"]}} if found["operators"] else None


# ------------------------------------------------------------------------------------------- diagnostics


def _float(value) -> float | None:
    return float(value) if _number(value) else None


def _count(value) -> int:
    return int(value) if _number(value) and value >= 0 else 0


def parse_stats(stats) -> dict | None:
    """A normalized ALNS_STATS (counts >= 0, seconds and times finite or None); None for anything else."""
    if not isinstance(stats, dict):
        return None
    operators = {}
    rows = stats.get("operators") if isinstance(stats.get("operators"), dict) else {}
    for name, row in rows.items():
        if isinstance(row, dict):
            counts = {k: _count(row.get(k)) for k in OPERATOR_KEYS if k != "seconds"}
            operators[str(name)] = counts | {"seconds": round(max(0.0, _float(row.get("seconds")) or 0.0), 6)}
    out = {"operators": operators}
    for key in ("first_feasible_s", "first_objective", "best_objective", "last_improvement_s"):
        out[key] = _float(stats.get(key))
    for key in ("moves", "restarts", "drift", "errors"):
        out[key] = _count(stats.get(key))
    if stats.get("truncated"):
        out["truncated"] = True
    return out


def diagnostics_of(row) -> dict | None:
    """The ALNS_STATS a development run printed (the last MARK line of its log tail), normalized; None without one."""
    for line in reversed(str(getattr(row, "log", "") or "").splitlines()):
        if line.startswith(MARK + " "):
            try:
                return parse_stats(json.loads(line[len(MARK) + 1:]))
            except ValueError:
                return None
    return None


def improvement(first: float | None, final: float | None, direction: str) -> float | None:
    """Direction-correct relative improvement from `first` to `final` (> 0 better: lower when minimizing, higher when
    maximizing), relative to max(|first|, 1e-9); None when either is missing."""
    if first is None or final is None:
        return None
    gain = (final - first) if direction == "maximize" else (first - final)
    return round(gain / max(abs(first), 1e-9), 9)


def case_record(row, stats: dict | None, direction: str) -> dict:
    """One run's development diagnostics: the outcome, the time to the first feasible answer and its objective, the
    improvement after it (direction-correct, to the checker's final objective) and its duration, moves by operator."""
    stats = stats or {}
    first, first_objective = stats.get("first_feasible_s"), stats.get("first_objective")
    final = row.objective if getattr(row, "ok", False) else None
    last = stats.get("last_improvement_s")
    return {"status": row.status, "seconds": row.seconds, "limit": row.limit,
            "first_feasible_s": first, "first_objective": first_objective, "final_objective": final,
            "improvement": improvement(first_objective, final, direction),
            "improvement_s": round(max(0.0, last - first), 6) if first is not None and last is not None else None,
            "after_first_s": round(max(0.0, float(row.seconds) - first), 6) if first is not None else None,
            "moves": stats.get("moves", 0), "restarts": stats.get("restarts", 0), "drift": stats.get("drift", 0),
            "errors": stats.get("errors", 0), "operators": dict(stats.get("operators") or {})}


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def summarize(records: list[dict]) -> dict:
    """Totals over case records: runs, feasible ones, the time to the first feasible answer (mean, max, missing) apart
    from the improvement after it, moves and drift, and each operator's summed counts and seconds with its acceptance
    and improvement rates."""
    firsts = [r["first_feasible_s"] for r in records if r.get("first_feasible_s") is not None]
    gains = [r["improvement"] for r in records if r.get("improvement") is not None]
    operators: dict[str, dict] = {}
    for r in records:
        for name, row in (r.get("operators") or {}).items():
            total = operators.setdefault(name, {k: 0 for k in OPERATOR_KEYS})
            for k in OPERATOR_KEYS:
                total[k] = round(total[k] + (row.get(k) or 0), 6) if k == "seconds" else total[k] + int(row.get(k) or 0)
    for row in operators.values():
        tried = row["attempted"]
        row["accept_rate"] = round(row["accepted"] / tried, 4) if tried else None
        row["improve_rate"] = round(row["improving"] / tried, 4) if tried else None
    return {"runs": len(records), "feasible": sum(1 for r in records if r.get("final_objective") is not None),
            "first_feasible_s": {"mean": _mean(firsts), "max": max(firsts) if firsts else None,
                                 "missing": len(records) - len(firsts)},
            "improvement": {"mean": _mean(gains), "min": min(gains) if gains else None, "runs": len(gains)},
            "moves": sum(int(r.get("moves") or 0) for r in records),
            "drift": sum(int(r.get("drift") or 0) for r in records), "operators": operators}


def collect(results, direction: str) -> dict | None:
    """Development diagnostics of a report's rows (those that printed ALNS_STATS): {"version", "cases": {case:
    case_record}, "summary": summarize}; None when no row did."""
    cases = {}
    for row in results:
        stats = diagnostics_of(row)
        if stats is not None:
            cases[row.case] = case_record(row, stats, direction)
    if not cases:
        return None
    return {"version": VERSION, "cases": cases, "summary": summarize(list(cases.values()))}


def artifact(found: dict | None, limit: int = 3000) -> str:
    """A3's "alns" artifact: per case the first feasible answer and the improvement after it, then the moves by
    operator over all cases."""
    if not found:
        return ""
    lines = ["ALNS development diagnostics (training cases; collected by the harness, never by the submitted program):"]
    for case, r in found["cases"].items():
        first = r["first_feasible_s"]
        head = (f"{case}: {r['status']}, " + (f"first feasible at {first:.3f} s (objective {r['first_objective']:.10g})"
                                              if first is not None and r["first_objective"] is not None else
                                              "no feasible answer recorded"))
        if r["improvement"] is not None:
            head += f"; then {100 * r['improvement']:+.3f}% to {r['final_objective']:.10g}"
            if r["improvement_s"] is not None:
                head += f" (last improvement {r['improvement_s']:.3f} s after the first answer)"
        head += f"; {r['moves']} moves, {r['restarts']} restarts, {r['drift']} drift, {r['errors']} errors"
        lines.append(head)
    ops = found["summary"]["operators"]
    if ops:
        lines.append("operator: attempted / accepted / repaired / improving moves, seconds")
        for name in sorted(ops, key=lambda k: -ops[k]["attempted"]):
            row = ops[name]
            lines.append(f"  {name}: {row['attempted']} / {row['accepted']} / {row['repaired']} / {row['improving']}, "
                         f"{row['seconds']:.3f} s")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


def development_row(candidate) -> dict | None:
    """What the development report (a paired line's variant table) shows of a candidate's training diagnostics
    (candidate.metrics["alns"], recorded by the evaluator of its A3 search): the summary without per-case rows."""
    found = (getattr(candidate, "metrics", None) or {}).get("alns")
    if not isinstance(found, dict) or not isinstance(found.get("summary"), dict):
        return None
    summary = found["summary"]
    return {"first_feasible_s": summary.get("first_feasible_s"), "improvement": summary.get("improvement"),
            "moves": summary.get("moves"), "drift": summary.get("drift"),
            "operators": {k: {f: v.get(f) for f in ("attempted", "accepted", "repaired", "improving", "seconds")}
                          for k, v in (summary.get("operators") or {}).items()}}


TEMPLATES = {"a2_alns": A2_CONTRACT, "a3_alns": A3_EVOLUTION, "alns_development": DEVELOPMENT_TAIL,
             "alns_layout": json.dumps(LAYOUT, sort_keys=True)}
