"""Fixed cut validator, run as a script in the ALGORITHM environment (needs highspy):
    python cut_validator.py <program.py> <instance.json> <out.json> [--known s1.json ...] [--certify]
        [--rounds 5] [--time-limit 60] [--tol 1e-6] [--max-certify 0]
Owner: SEARCH agent. Not imported by the framework. Not editable by A4's search.

What a run can establish (issue 15). A refutation (a known feasible solution or a verified integer point that a cut
removes) is conclusive for the family. A certificate is not a proof: it covers the cuts generated on THIS instance in
THIS run (an individual use), and only when every one of them was certified (--max-certify 0, the default: every
distinct cut, none skipped; a positive value certifies a sample and the family can then only stay "open"). It says
nothing about the cuts the family would generate elsewhere: approving a family for the solver needs a reviewed
general proof (fora.coordinator._Run.admit, A5's C4 review).

Loads the composed program (runpy, run_name != "__main__"), builds the exported model of the instance
(export_model), solves its LP relaxation with HiGHS, calls separate(instance, point, r) for a few rounds
to collect cuts (coefs, sense, rhs, family), adding them as rows and re-solving between rounds. For each
cut: checks every known feasible solution mapped by to_variables (a violation beyond the relative
tolerance is a witness; a known solution that does not satisfy the exported model itself is reported as a
mapping error and judges nothing); with --certify, maximizes the violation (a.x - b) over the integer
model (time-limited HiGHS MIP, mip_rel_gap 0): a proven upper bound <= tolerance certifies the cut, a
verified integer point with positive violation refutes it (the point is the witness), anything else is
open. Cuts naming unknown variables are unmapped (held, never added). Every distinct cut of every family is kept,
checked against every known solution and certified (at most --max-certify per family when positive: a sample); issue
15: no capped prefix (an earlier --max-cuts kept the first 200 and never checked the rest). Every family is reported,
declared or not: the caller rejects a module whose cuts carry a family it did not declare. Writes per-family counts,
statuses, witnesses and timings to out.json:

    {"ok", "error", "instance", "model": {variables, constraints, integer}, "lp_status", "bound0",
     "final_bound", "bound_gain", "rounds": [{round, cuts, violated, seconds, bound}], "separation_seconds",
     "separate_errors", "known_checked", "known_errors", "max_certify",
     "families": {family: {status: refuted|certified|open, scope: instance|sample|None, cuts, distinct, checked,
                           violated_known, certified, refuted, open, unchecked, unmapped, malformed,
                           refuted_cuts: [{index, source, cut, violation}], witness, notes, certify_seconds}},
     "seconds"}

status "certified" = every distinct cut generated on this instance was certified (scope "instance": a certificate
for this individual use, never a proof of the family); "open" with scope "sample" = only some were; "refuted" = a
cut removes a feasible solution (refuted_cuts gives its 0-based index among the family's distinct cuts, in the
order generated). Per distinct cut, one verdict: "checked" counts only the definitive ones (certified or refuted);
"open" counts the cuts skipped because the deadline was near or left without a certificate by their time limit;
"unchecked" those never certified (after the family was refuted, outside a sample, or without --certify). A family
with an open or unchecked cut is not fully checked.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import runpy
import sys
import time
import traceback

INF = float("inf")
MAX_WITNESS_ENTRIES = 200
SENSES = ("<=", ">=", "==")


# ---------------------------------------------------------------------------------------------- model


class Model:
    def __init__(self, data: dict):
        if not isinstance(data, dict):
            raise ValueError("export_model must return a dict")
        self.maximize = str(data.get("sense", "minimize")).lower().startswith("max")
        variables = data.get("variables")
        if not isinstance(variables, dict) or not variables:
            raise ValueError("export_model: 'variables' must be a non-empty {name: [lb, ub, type]} map")
        self.names = [str(n) for n in variables]
        self.index = {n: i for i, n in enumerate(self.names)}
        self.lb, self.ub, self.integer = [], [], []
        for name, spec in variables.items():
            spec = list(spec) if isinstance(spec, (list, tuple)) else [spec]
            lb = spec[0] if len(spec) > 0 else 0.0
            ub = spec[1] if len(spec) > 1 else None
            kind = str(spec[2]).upper() if len(spec) > 2 else "C"
            lb = -INF if lb is None else float(lb)
            ub = INF if ub is None else float(ub)
            if kind == "B":
                lb, ub = max(lb, 0.0), min(ub, 1.0)
            self.lb.append(lb)
            self.ub.append(ub)
            self.integer.append(kind in ("I", "B"))
        self.objective = self._coefs(data.get("objective") or {}, "objective")
        self.constant = float(data.get("constant") or 0.0)
        self.rows = []
        for k, row in enumerate(data.get("constraints") or []):
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                raise ValueError(f"export_model: constraint {k} is not [coefs, lo, hi]")
            coefs, lo, hi = row
            self.rows.append((self._coefs(coefs, f"constraint {k}"), -INF if lo is None else float(lo),
                              INF if hi is None else float(hi)))

    def _coefs(self, coefs, where: str) -> dict[int, float]:
        if not isinstance(coefs, dict):
            raise ValueError(f"export_model: {where} coefficients must be a {{name: coef}} map")
        out: dict[int, float] = {}
        for name, coef in coefs.items():
            if name not in self.index:
                raise ValueError(f"export_model: {where} uses unknown variable {name!r}")
            out[self.index[name]] = out.get(self.index[name], 0.0) + float(coef)
        return out

    @property
    def has_integers(self) -> bool:
        return any(self.integer)


def build_highs(model: Model, *, integer: bool, time_limit: float, costs: dict[int, float] | None = None,
                maximize: bool | None = None):
    import highspy
    import numpy as np

    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", max(0.5, float(time_limit)))
    if integer:
        h.setOptionValue("mip_rel_gap", 0.0)
        h.setOptionValue("mip_abs_gap", 1e-9)
    n = len(model.names)
    h.addVars(n, np.array(model.lb, dtype=float), np.array(model.ub, dtype=float))
    objective = model.objective if costs is None else costs
    if objective:
        idx = np.array(sorted(objective), dtype=np.int32)
        h.changeColsCost(len(idx), idx, np.array([objective[i] for i in idx], dtype=float))
    add_rows(h, model.rows)
    if integer and model.has_integers:
        idx = np.array([i for i, flag in enumerate(model.integer) if flag], dtype=np.int32)
        h.changeColsIntegrality(len(idx), idx, np.array([highspy.HighsVarType.kInteger] * len(idx)))
    maximize = model.maximize if maximize is None else maximize
    h.changeObjectiveSense(highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize)
    return h


def add_rows(h, rows) -> None:
    import numpy as np

    if not rows:
        return
    starts, index, value, lower, upper = [], [], [], [], []
    for coefs, lo, hi in rows:
        starts.append(len(index))
        for i, a in coefs.items():
            index.append(i)
            value.append(a)
        lower.append(lo)
        upper.append(hi)
    h.addRows(len(rows), np.array(lower, dtype=float), np.array(upper, dtype=float), len(index),
              np.array(starts, dtype=np.int32), np.array(index, dtype=np.int32), np.array(value, dtype=float))


def status_name(h) -> str:
    return h.modelStatusToString(h.getModelStatus())


# ----------------------------------------------------------------------------------------------- cuts


def parse_cut(cut, model: Model):
    """(coefs by index, sense, rhs, family) or raises ValueError (malformed) / KeyError (unmapped)."""
    if not isinstance(cut, (list, tuple)) or len(cut) != 4:
        raise ValueError("a cut must be a 4-tuple (coefs, sense, rhs, family)")
    coefs, sense, rhs, family = cut
    if not isinstance(coefs, dict) or not coefs:
        raise ValueError("cut coefficients must be a non-empty {name: coef} map")
    if sense not in SENSES:
        raise ValueError(f"cut sense {sense!r} is not one of {SENSES}")
    rhs = float(rhs)
    if not math.isfinite(rhs):
        raise ValueError("cut rhs is not finite")
    out: dict[int, float] = {}
    for name, coef in coefs.items():
        if name not in model.index:
            raise KeyError(name)
        coef = float(coef)
        if not math.isfinite(coef):
            raise ValueError("cut coefficient is not finite")
        out[model.index[name]] = out.get(model.index[name], 0.0) + coef
    return out, sense, rhs, str(family)


def cut_row(cut) -> tuple[dict[int, float], float, float]:
    coefs, sense, rhs, _ = cut
    return coefs, (-INF if sense == "<=" else rhs), (INF if sense == ">=" else rhs)


def violation(cut, x: list[float]) -> tuple[float, float]:
    """(violation, scale): violation > tol * scale means x violates the cut."""
    coefs, sense, rhs, _ = cut
    terms = [a * x[i] for i, a in coefs.items()]
    lhs = sum(terms)
    scale = max(1.0, abs(rhs), sum(abs(t) for t in terms))
    if sense == "<=":
        return lhs - rhs, scale
    if sense == ">=":
        return rhs - lhs, scale
    return abs(lhs - rhs), scale


def describe_cut(cut, model: Model) -> dict:
    coefs, sense, rhs, family = cut
    items = sorted(coefs.items(), key=lambda kv: -abs(kv[1]))
    shown = {model.names[i]: a for i, a in items[:50]}
    return {"family": family, "coefs": shown, "terms": len(coefs), "sense": sense, "rhs": rhs}


def point_entries(model: Model, x: list[float]) -> dict:
    nonzero = [(model.names[i], v) for i, v in enumerate(x) if abs(v) > 1e-9]
    return dict(nonzero[:MAX_WITNESS_ENTRIES])


def model_violation(model: Model, x: list[float], tol: float) -> str | None:
    """The first way x fails the exported model (bounds, integrality, rows), or None."""
    for i, v in enumerate(x):
        if not math.isfinite(v):
            return f"{model.names[i]} is not finite"
        slack = tol * max(1.0, abs(v))
        if v < model.lb[i] - slack or v > model.ub[i] + slack:
            return f"{model.names[i]} = {v:g} is outside [{model.lb[i]:g}, {model.ub[i]:g}]"
        if model.integer[i] and abs(v - round(v)) > 1e-6:
            return f"{model.names[i]} = {v:g} is not integral"
    for k, (coefs, lo, hi) in enumerate(model.rows):
        terms = [a * x[i] for i, a in coefs.items()]
        lhs = sum(terms)
        slack = tol * max(1.0, abs(lo) if math.isfinite(lo) else 0.0, abs(hi) if math.isfinite(hi) else 0.0,
                          sum(abs(t) for t in terms))
        if lhs < lo - slack or lhs > hi + slack:
            return f"constraint {k}: {lhs:g} is outside [{lo:g}, {hi:g}]"
    return None


def certify_cut(model: Model, cut, limit: float, tol: float) -> tuple[str, dict | None, str]:
    """Exact check of max_{x in X} violation: (status, witness, note)."""
    coefs, sense, rhs, _ = cut
    directions = [1.0] if sense == "<=" else [-1.0] if sense == ">=" else [1.0, -1.0]
    threshold = tol * max(1.0, abs(rhs), sum(abs(a) for a in coefs.values()))
    for d in directions:
        h = build_highs(model, integer=True, time_limit=limit, costs={i: d * a for i, a in coefs.items()},
                        maximize=True)
        h.run()
        status = status_name(h)
        info = h.getInfo()
        solution = h.getSolution()
        x = list(solution.col_value) if getattr(solution, "value_valid", False) else []
        if x:
            point = [round(v) if model.integer[i] else v for i, v in enumerate(x)]
            if model_violation(model, point, 1e-7) is None:
                amount, scale = violation(cut, point)
                if amount > tol * scale:
                    return "refuted", {"source": "mip", "cut": describe_cut(cut, model), "violation": amount,
                                       "point": point_entries(model, point)}, status
        if status == "Infeasible":
            return "open", None, "the integer model is infeasible"
        if model.has_integers:
            bound = info.mip_dual_bound
        else:
            bound = info.objective_function_value if status == "Optimal" else INF
        if bound is None or not math.isfinite(bound) or bound - d * rhs > threshold:
            return "open", None, f"no certificate ({status}, bound {bound})"
    return "certified", None, "optimal violation <= tolerance"


# ----------------------------------------------------------------------------------------------- main


MAX_REFUTED_SHOWN = 5


def new_family() -> dict:
    return {"status": "open", "scope": None, "cuts": 0, "distinct": 0, "checked": 0, "violated_known": 0,
            "certified": 0, "refuted": 0, "open": 0, "unchecked": 0, "unmapped": 0, "malformed": 0, "refuted_cuts": [],
            "witness": None, "notes": [], "certify_seconds": 0.0, "_cuts": [], "_seen": set(), "_verdict": []}


def refute(stats: dict, index: int, source: str, cut, model: Model, amount: float) -> None:
    """Record cut `index` of a family as refuted (a feasible point violates it)."""
    if stats["_verdict"][index] == "refuted":
        return
    stats["_verdict"][index] = "refuted"
    if len(stats["refuted_cuts"]) < MAX_REFUTED_SHOWN:
        stats["refuted_cuts"].append({"index": index, "source": source, "cut": describe_cut(cut, model),
                                      "violation": amount})


def tally(stats: dict) -> None:
    """A family's per-cut verdicts as counts. Only a definitive verdict (certified, refuted) counts as checked: a cut
    skipped because the deadline was near, or left without a certificate by its time limit, is "open"; one never
    certified (the family was refuted first, outside a --max-certify sample, no --certify) is "unchecked"."""
    verdicts = stats["_verdict"]
    stats["checked"] = sum(1 for v in verdicts if v in ("certified", "refuted"))
    stats["open"] = sum(1 for v in verdicts if v == "open")
    stats["unchecked"] = sum(1 for v in verdicts if v == "unchecked")


def validate(args, result: dict) -> None:
    start = time.time()
    deadline = start + args.time_limit
    with contextlib.redirect_stdout(sys.stderr):
        namespace = runpy.run_path(args.program, run_name="fora_cut_validator")
    for name in ("export_model", "to_variables", "separate"):
        if not callable(namespace.get(name)):
            raise ValueError(f"the program does not define {name}()")
    export_model, to_variables, separate = namespace["export_model"], namespace["to_variables"], namespace["separate"]
    with open(args.instance) as handle:
        instance = json.load(handle)
    with contextlib.redirect_stdout(sys.stderr):
        model = Model(export_model(instance))
    result["model"] = {"variables": len(model.names), "constraints": len(model.rows),
                       "integer": sum(model.integer)}
    families: dict[str, dict] = {}
    result["families"] = families

    def family(name: str) -> dict:
        return families.setdefault(name, new_family())

    # LP relaxation and separation rounds
    separation_end = start + 0.4 * args.time_limit if args.certify else deadline
    h = build_highs(model, integer=False, time_limit=max(1.0, separation_end - time.time()))
    h.run()
    result["lp_status"] = status_name(h)
    rounds = result["rounds"] = []
    separation_seconds = 0.0
    if result["lp_status"] == "Optimal":
        x = list(h.getSolution().col_value)
        bound = h.getInfo().objective_function_value + model.constant
        result["bound0"] = result["final_bound"] = bound
        for r in range(args.rounds):
            if time.time() > separation_end:
                break
            point = {model.names[i]: v for i, v in enumerate(x)}
            began = time.time()
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    cuts = separate(instance, point, r)
            except Exception:
                result["separate_errors"].append(traceback.format_exc()[-1500:])
                break
            seconds = time.time() - began
            separation_seconds += seconds
            rows, violated, count = [], 0, 0
            for raw in list(cuts or []):
                count += 1
                try:
                    cut = parse_cut(raw, model)
                except KeyError as missing:
                    name = str(raw[3]) if isinstance(raw, (list, tuple)) and len(raw) == 4 else "?"
                    stats = family(name)
                    stats["unmapped"] += 1
                    if len(stats["notes"]) < 5:
                        stats["notes"].append(f"unknown variable {missing}")
                    continue
                except (ValueError, TypeError) as error:
                    name = str(raw[3]) if isinstance(raw, (list, tuple)) and len(raw) == 4 else "?"
                    stats = family(name)
                    stats["malformed"] += 1
                    if len(stats["notes"]) < 5:
                        stats["notes"].append(str(error)[:200])
                    continue
                stats = family(cut[3])
                stats["cuts"] += 1
                key = (tuple(sorted(cut[0].items())), cut[1], cut[2])
                if key not in stats["_seen"]:
                    stats["_seen"].add(key)
                    stats["distinct"] += 1
                    stats["_cuts"].append(cut)  # every distinct cut is checked (issue 15: no capped prefix)
                    stats["_verdict"].append("unchecked")
                amount, scale = violation(cut, x)
                if amount > args.tol * scale:
                    violated += 1
                rows.append(cut_row(cut))
            rounds.append({"round": r, "cuts": count, "violated": violated, "seconds": round(seconds, 4),
                           "bound": bound})
            if not rows:
                break
            add_rows(h, rows)
            h.run()
            status = status_name(h)
            if status != "Optimal":
                result["lp_status"] = f"{status} after round {r}"
                break
            x = list(h.getSolution().col_value)
            bound = h.getInfo().objective_function_value + model.constant
            result["final_bound"] = bound
        bound0, final = result["bound0"], result["final_bound"]
        improvement = (bound0 - final) if model.maximize else (final - bound0)
        result["bound_gain"] = max(0.0, improvement) / max(1.0, abs(bound0))
    result["separation_seconds"] = round(separation_seconds, 4)

    # known feasible solutions
    for path in args.known:
        try:
            with open(path) as handle:
                solution = json.load(handle)
            with contextlib.redirect_stdout(sys.stderr):
                values = to_variables(instance, solution)
            if not isinstance(values, dict):
                raise ValueError("to_variables did not return a {name: value} map")
            unknown = [n for n in values if n not in model.index]
            x = [0.0] * len(model.names)
            for name, value in values.items():
                if name in model.index:
                    x[model.index[name]] = float(value)
        except Exception as error:
            result["known_errors"].append(f"{path}: {type(error).__name__}: {str(error)[:300]}")
            continue
        broken = model_violation(model, x, args.tol)
        if broken:
            result["known_errors"].append(f"{path}: the mapped solution does not satisfy the exported model "
                                          f"({broken}); the model export or to_variables is inconsistent")
            continue
        if unknown:
            result["known_errors"].append(f"{path}: to_variables returned {len(unknown)} names that are not "
                                          f"model variables, e.g. {unknown[:3]}")
        result["known_checked"] += 1
        for name, stats in families.items():
            for index, cut in enumerate(stats["_cuts"]):
                amount, scale = violation(cut, x)
                if amount > args.tol * scale:
                    stats["violated_known"] += 1
                    refute(stats, index, "known", cut, model, amount)
                    if stats["witness"] is None:
                        values = {model.names[i]: x[i] for i in list(cut[0])[:MAX_WITNESS_ENTRIES]}
                        stats["witness"] = {"source": "known", "solution": path, "cut": describe_cut(cut, model),
                                            "violation": amount, "point": values}

    # exact certification: every distinct kept cut (a positive --max-certify: a sample of each family)
    result["max_certify"] = args.max_certify
    if args.certify:
        sample = args.max_certify if args.max_certify > 0 else None
        pending = [(name, index, cut) for name, stats in families.items()
                   for index, cut in list(enumerate(stats["_cuts"]))[:sample]]
        for k, (name, index, cut) in enumerate(pending):
            stats = families[name]
            if stats["refuted"] or stats["violated_known"]:
                continue  # the family is refuted already: its remaining cuts stay unchecked
            left = deadline - time.time()
            if left <= 0.5:
                stats["open"] += 1
                stats["_verdict"][index] = "open"
                continue
            began = time.time()
            status, witness, note = certify_cut(model, cut, max(0.5, left / max(1, len(pending) - k)), args.tol)
            stats["certify_seconds"] = round(stats["certify_seconds"] + time.time() - began, 3)
            stats[status] += 1
            if status == "refuted":
                refute(stats, index, "mip", cut, model, float((witness or {}).get("violation") or 0.0))
                if stats["witness"] is None:
                    stats["witness"] = witness
            else:
                stats["_verdict"][index] = status
            if status == "open" and len(stats["notes"]) < 5:
                stats["notes"].append(note)

    for name, stats in families.items():
        tally(stats)
        every = (args.certify and stats["distinct"] > 0 and stats["certified"] == stats["distinct"]
                 and not stats["open"] and not stats["unchecked"] and not stats["unmapped"] and not stats["malformed"])
        if stats["violated_known"] or stats["refuted"]:
            stats["status"] = "refuted"
        elif every:
            stats["status"], stats["scope"] = "certified", "instance"
            stats["notes"].append(f"all {stats['checked']} distinct cut(s) generated on this instance are certified: a "
                                  "certificate for this use only, not a proof for other cuts of the family")
        else:
            stats["status"] = "open"
            if args.certify and stats["certified"]:
                stats["scope"] = "sample"
                stats["notes"].append(f"{stats['certified']} of {stats['distinct']} distinct cut(s) certified: a sample "
                                      "check, not a certificate of this use and not a proof of the family")
            if args.certify and (stats["open"] or stats["unchecked"]):
                stats["notes"].append(f"not fully checked: {stats['checked']} of {stats['distinct']} distinct cut(s) "
                                      f"checked, {stats['open']} open (no certificate within the time limit), "
                                      f"{stats['unchecked']} unchecked")
        del stats["_cuts"], stats["_seen"], stats["_verdict"]
    result["ok"] = True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("program")
    parser.add_argument("instance")
    parser.add_argument("out")
    parser.add_argument("--known", nargs="*", default=[])
    parser.add_argument("--certify", action="store_true")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--time-limit", type=float, default=60.0)
    parser.add_argument("--tol", type=float, default=1e-6)
    parser.add_argument("--max-certify", type=int, default=0, help="0: certify every distinct cut (default); "
                        "a positive number certifies a sample of that many per family (never a certificate)")
    args = parser.parse_args(argv)
    result = {"ok": False, "error": None, "instance": args.instance, "families": {}, "rounds": [],
              "separate_errors": [], "known_checked": 0, "known_errors": [], "bound0": None, "final_bound": None,
              "bound_gain": None, "separation_seconds": 0.0}
    start = time.time()
    try:
        validate(args, result)
    except Exception as error:
        result["ok"] = False
        result["error"] = f"{type(error).__name__}: {error}\n" + traceback.format_exc()[-1500:]
        for stats in result.get("families", {}).values():
            if "_verdict" in stats:
                tally(stats)
            stats.pop("_cuts", None)
            stats.pop("_seen", None)
            stats.pop("_verdict", None)
    result["seconds"] = round(time.time() - start, 3)
    with open(args.out, "w") as handle:
        json.dump(result, handle, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
