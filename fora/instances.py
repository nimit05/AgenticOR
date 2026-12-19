"""Synthetic instances (architecture section 7, data separation). Owner: INFRA agent.

A model writes a generator from the statement, the schemas and structural statistics of the public
instances (never their raw data). Generated instances must have the public instances' structure
(same keys, types and nesting; sizes may differ). Feasibility evidence: the generator may return a
witness solution, accepted only if the published checker (or A5's verifier when no checker exists)
accepts it; otherwise a caller's solver run proves feasibility later.

Two independent uses:
  - the coordinator: TRAIN (A3/A4 feedback) and VALIDATION (selection) cases;
  - A5, in its own context: STRESS cases (held out; larger, tighter, edge cases).
"""

from pathlib import Path

from fora.types import Case, Context, Problem


class GeneratorFailed(RuntimeError):
    pass


def write_generator(problem: Problem, ctx: Context, *, role: str, purpose: str, feedback: str = "") -> str:
    """Ask the model (via ctx.ask(role, ...)) for a module defining
        generate(seed: int, scale: float) -> {"instance": dict, "witness": dict | None}
    `purpose` steers it ("diverse realistic training instances", "hard but feasible stress instances").
    Returns the source after fora.safety.check(code, entry="generate", arity=2)."""
    raise NotImplementedError


def generate(problem: Problem, code: str, ctx: Context, *, kind: str, scales: list[float], out_dir: Path,
             seed: int, per_scale: int = 1, time_limit: int | None = None) -> tuple[list[Case], list[str]]:
    """Run the generator in the algorithm environment (engine.run_helper), write instances to out_dir,
    check structure against the public instances, check witnesses with the published checker. `scale` is a
    multiple of the largest public instance's size. Returns (cases of `kind`, problems found). Cases use
    the public time limit unless `time_limit` is given; reference stays None."""
    raise NotImplementedError


def make(problem: Problem, ctx: Context, *, role: str, purpose: str, kind: str, scales: list[float],
         out_dir: Path, seed: int, repairs: int = 2) -> list[Case]:
    """write_generator + generate with up to `repairs` model repairs on failures. Raises GeneratorFailed."""
    raise NotImplementedError


def signature(value) -> object:
    """Structural signature of a JSON value (keys, types, nesting; list lengths ignored)."""
    raise NotImplementedError
