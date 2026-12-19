"""Fixed integration check, run as a script in the ALGORITHM environment by A2's integrate():

    python a2_integration_check.py <program.py> <instance.json> <out.json> [--solution s.json] [--lp-seconds S]

Loads the composed program without running its loader (runpy, run_name "fora_integration"), checks the
model export_model() returns for the instance, computes a point (the LP relaxation when scipy solves it in
time, else zero clipped to the bounds), calls separate(instance, point, 0) at the zero point and at the LP
point, and checks that every cut is well formed and uses only the model's variable names. With --solution,
also checks that to_variables() maps that solution onto model variables. Writes a JSON verdict:
{"ok", "errors", "unknown", "unknown_count", "variables", "constraints", "cuts", "lp", "seconds"}.
Owner: A1A2 agent. Not imported by the framework and not editable by any search.
"""

import argparse
import json
import math
import runpy
import time
import traceback

MAX_REPORTED = 10
MAX_LP_NONZEROS = 2_000_000
SENSES = ("<=", ">=", "==")


def _number(value) -> bool:
    if value is None or isinstance(value, (bool, str)):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _bound(value) -> bool:
    return value is None or _number(value) or (isinstance(value, float) and math.isinf(value))


def check_model(model) -> list[str]:
    if not isinstance(model, dict):
        return ["export_model() did not return a dict"]
    errors = []
    if model.get("sense") not in ("minimize", "maximize"):
        errors.append('model "sense" must be "minimize" or "maximize"')
    variables = model.get("variables")
    if not isinstance(variables, dict) or not variables:
        return errors + ['model "variables" must be a non-empty {name: [lb, ub, "C"|"I"]} dict']
    for name, spec in variables.items():
        if not isinstance(name, str) or not isinstance(spec, (list, tuple)) or len(spec) != 3 \
                or not _bound(spec[0]) or not _bound(spec[1]) or spec[2] not in ("C", "I"):
            errors.append(f"variable {name!r}: expected [lb, ub, 'C'|'I'], got {spec!r}"[:200])
            if len(errors) >= MAX_REPORTED:
                return errors
    objective = model.get("objective", {})
    if not isinstance(objective, dict):
        errors.append('model "objective" must be a {name: coef} dict')
    else:
        unknown = [n for n in objective if n not in variables]
        if unknown:
            errors.append(f"objective uses unknown variables {unknown[:MAX_REPORTED]}")
    if not _number(model.get("constant", 0.0)):
        errors.append('model "constant" must be a number')
    constraints = model.get("constraints", [])
    if not isinstance(constraints, list):
        return errors + ['model "constraints" must be a list of [coefs, lo, hi] rows']
    for k, row in enumerate(constraints):
        if not isinstance(row, (list, tuple)) or len(row) != 3 or not isinstance(row[0], dict) \
                or not _bound(row[1]) or not _bound(row[2]):
            errors.append(f"constraint {k}: expected [{{name: coef}}, lo, hi], got {str(row)[:120]}")
        else:
            unknown = [n for n in row[0] if n not in variables]
            if unknown:
                errors.append(f"constraint {k} uses unknown variables {unknown[:MAX_REPORTED]}")
        if len(errors) >= MAX_REPORTED:
            break
    return errors


def zero_point(model) -> dict:
    point = {}
    for name, (lb, ub, _kind) in model["variables"].items():
        value = 0.0
        if lb is not None and value < lb:
            value = float(lb)
        if ub is not None and value > ub:
            value = float(ub)
        point[name] = value
    return point


def lp_point(model, seconds: float):
    """(point, status text); point is None when the LP is not solved."""
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_array

    names = list(model["variables"])
    index = {n: k for k, n in enumerate(names)}
    sign = -1.0 if model["sense"] == "maximize" else 1.0
    c = np.array([sign * float(model.get("objective", {}).get(n, 0.0)) for n in names])
    lb = np.array([-np.inf if v[0] is None else float(v[0]) for v in model["variables"].values()])
    ub = np.array([np.inf if v[1] is None else float(v[1]) for v in model["variables"].values()])
    rows, cols, vals, lo, hi = [], [], [], [], []
    for r, (coefs, low, high) in enumerate(model.get("constraints", [])):
        for name, coef in coefs.items():
            rows.append(r)
            cols.append(index[name])
            vals.append(float(coef))
        lo.append(-np.inf if low is None else float(low))
        hi.append(np.inf if high is None else float(high))
    if len(vals) > MAX_LP_NONZEROS:
        return None, f"LP skipped ({len(vals)} nonzeros)"
    constraints = ()
    if lo:
        matrix = coo_array((vals, (rows, cols)), shape=(len(lo), len(names))).tocsr()
        constraints = LinearConstraint(matrix, np.array(lo), np.array(hi))
    result = milp(c, constraints=constraints, integrality=np.zeros(len(names)), bounds=Bounds(lb, ub),
                  options={"time_limit": max(1.0, seconds)})
    if result.x is None:
        return None, f"LP not solved (status {result.status}: {result.message})"
    return dict(zip(names, (float(v) for v in result.x))), "optimal" if result.status == 0 else f"status {result.status}"


def check_cuts(cuts, names) -> tuple[int, set, list[str]]:
    if cuts is None:
        return 0, set(), []
    try:
        cuts = list(cuts)
    except TypeError:
        return 0, set(), ["separate() did not return a list of cuts"]
    unknown, errors = set(), []
    for k, cut in enumerate(cuts):
        if not isinstance(cut, (tuple, list)) or len(cut) != 4:
            errors.append(f"cut {k} is not a (coefs, sense, rhs, family) tuple")
            continue
        coefs, sense, rhs, family = cut
        if not isinstance(coefs, dict) or not coefs:
            errors.append(f"cut {k}: coefs must be a non-empty {{name: coef}} dict")
            continue
        unknown.update(n for n in coefs if n not in names)
        if not all(_number(v) for v in coefs.values()):
            errors.append(f"cut {k}: a coefficient is not a finite number")
        if sense not in SENSES:
            errors.append(f"cut {k}: sense {sense!r} is not one of {SENSES}")
        if not _number(rhs):
            errors.append(f"cut {k}: rhs {rhs!r} is not a finite number")
        if not isinstance(family, str) or not family:
            errors.append(f"cut {k}: family must be a non-empty string")
        if len(errors) >= MAX_REPORTED:
            break
    return len(cuts), unknown, errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("program")
    parser.add_argument("instance")
    parser.add_argument("out")
    parser.add_argument("--solution")
    parser.add_argument("--lp-seconds", type=float, default=20.0)
    args = parser.parse_args()
    start = time.monotonic()
    verdict = {"ok": False, "errors": [], "unknown": [], "unknown_count": 0, "variables": 0, "constraints": 0,
               "cuts": {}, "lp": "", "seconds": 0.0, "mapping_checked": False}
    unknown: set = set()
    try:
        namespace = runpy.run_path(args.program, run_name="fora_integration")
        missing = [n for n in ("export_model", "to_variables", "separate") if not callable(namespace.get(n))]
        if missing:
            verdict["errors"].append(f"the composed program does not define {missing}")
            raise SystemExit
        with open(args.instance) as file:
            instance = json.load(file)
        model = namespace["export_model"](instance)
        errors = check_model(model)
        if errors:
            verdict["errors"] += errors
            raise SystemExit
        names = set(model["variables"])
        verdict["variables"], verdict["constraints"] = len(names), len(model.get("constraints", []))
        points = [("zero", zero_point(model))]
        try:
            lp, verdict["lp"] = lp_point(model, args.lp_seconds)
            if lp is not None:
                points.append(("lp", lp))
        except Exception as error:  # the LP point is optional
            verdict["lp"] = f"LP failed: {type(error).__name__}: {str(error)[:200]}"
        for label, point in points:
            try:
                cuts = namespace["separate"](instance, dict(point), 0)
            except Exception as error:
                verdict["errors"].append(f"separate() raised at the {label} point: {type(error).__name__}: {str(error)[:200]}")
                continue
            count, bad, errors = check_cuts(cuts, names)
            verdict["cuts"][label] = count
            unknown |= bad
            verdict["errors"] += errors
        if args.solution:
            with open(args.solution) as file:
                solution = json.load(file)
            values = namespace["to_variables"](instance, solution)
            if not isinstance(values, dict):
                verdict["errors"].append("to_variables() did not return a {name: value} dict")
            else:
                unknown |= {n for n in values if n not in names}
                verdict["mapping_checked"] = True
    except SystemExit:
        pass
    except Exception:
        verdict["errors"].append(traceback.format_exc(limit=4)[-1500:])
    verdict["unknown"] = sorted(map(str, unknown))[:MAX_REPORTED]
    verdict["unknown_count"] = len(unknown)
    verdict["ok"] = not verdict["errors"] and not unknown
    verdict["seconds"] = round(time.monotonic() - start, 3)
    with open(args.out, "w") as file:
        json.dump(verdict, file, indent=1)


if __name__ == "__main__":
    main()
