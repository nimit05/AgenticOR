"""Fixed probe of a decomposition proposal's model program, run as a script in the ALGORITHM environment (plan task 12):
    python relaxation_probe.py <program.py> <instance.json> <out.json> [--prices prices.json]
Owner: SEARCH agent. Not imported by the framework; imports nothing from fora. Not editable by A4.

Loads the model program (runpy, run_name != "__main__"; the framework safety-checked it with entry relaxation_model)
and calls relaxation_model(instance), which must return {"model": <export_model-shaped dict>, "relaxed": [row index,
...], "requirements": {row index: requirement id}}. With --prices (a JSON list of {row index: price} maps) it also
calls claimed_bound(instance, prices) for each, the bound the proposal's solver would claim (original sense). Writes:

    {"ok", "error", "declared", "claimed_bound": bool, "claims": [float, ...] | null, "seconds"}

The framework (fora.agents.a4_research.check_bounds) enumerates the declared model with fora.relaxation and orders
every value against an independently proven optimum; nothing here decides validity.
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


def _plain(value):
    """The declared model as plain JSON (keys as strings, numbers as floats or ints)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"{type(value).__name__} is not a plain JSON value")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("program")
    parser.add_argument("instance")
    parser.add_argument("out")
    parser.add_argument("--prices")
    args = parser.parse_args(argv)
    result = {"ok": False, "error": None, "declared": None, "claimed_bound": False, "claims": None}
    start = time.time()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            namespace = runpy.run_path(args.program, run_name="fora_relaxation_probe")
        model = namespace.get("relaxation_model")
        if not callable(model):
            raise ValueError("the program does not define relaxation_model(instance)")
        with open(args.instance) as handle:
            instance = json.load(handle)
        with contextlib.redirect_stdout(sys.stderr):
            declared = model(instance)
        if not isinstance(declared, dict) or not isinstance(declared.get("model"), dict):
            raise ValueError('relaxation_model must return {"model": ..., "relaxed": [...], "requirements": {...}}')
        result["declared"] = _plain({"model": declared["model"], "relaxed": list(declared.get("relaxed") or []),
                                     "requirements": dict(declared.get("requirements") or {})})
        bound = namespace.get("claimed_bound")
        result["claimed_bound"] = callable(bound)
        if args.prices and callable(bound):
            with open(args.prices) as handle:
                vectors = json.load(handle)
            claims = []
            for prices in vectors:
                with contextlib.redirect_stdout(sys.stderr):
                    value = float(bound(instance, {int(k): float(v) for k, v in prices.items()}))
                claims.append(value if math.isfinite(value) else str(value))
            result["claims"] = claims
        result["ok"] = True
    except Exception as error:  # noqa: BLE001 - every failure is reported, never raised
        result["error"] = f"{type(error).__name__}: {error}\n" + traceback.format_exc()[-1500:]
    result["seconds"] = round(time.time() - start, 3)
    with open(args.out, "w") as handle:
        json.dump(result, handle, allow_nan=False, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
