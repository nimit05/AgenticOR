"""Fixed cut validator, run as a script in the ALGORITHM environment (needs highspy):
    python cut_validator.py <program.py> <instance.json> <out.json> [--known s1.json ...] [--certify]
Owner: SEARCH agent. Not imported by the framework. Not editable by A4's search.

Loads the composed program (runpy, run_name != "__main__"), builds the exported model of the instance
(export_model), solves its LP relaxation with HiGHS, calls separate(instance, point, r) for a few rounds
to collect cuts (coefs, sense, rhs, family). For each cut: checks every known feasible solution mapped by
to_variables (a violation beyond tolerance is a witness); with --certify, maximizes (a.x - b) over the
integer model (time-limited HiGHS MIP): optimal <= tol certifies, > tol refutes with a witness, otherwise
open. Writes per-family counts, statuses, witnesses and timings to out.json.
"""

if __name__ == "__main__":
    raise SystemExit("not implemented")
