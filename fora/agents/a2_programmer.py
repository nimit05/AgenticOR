"""A2 - systems programmer (architecture sections 1, 3). Owner: A1A2 agent.

Translates the reviewed model into an efficient solver with open-source tools, keeps input handling,
output reconstruction and validation outside the evolvable blocks, reserves time for validation and
output, retains a feasible fallback, and maps every requirement to a model constraint, data structure or
check. Repairs implementation defects reported by A5. Integrates A3/A4 changes (checks compatibility).
The generated-solver contract is in CONTRACTS.md.
"""

from fora.types import Candidate, Context, Formulation, Method, Problem, Report, Review


class BuildFailed(RuntimeError):
    """No runnable candidate within the repair budget. Carries the last report in .report (may be None)."""

    def __init__(self, message: str, report: Report | None = None):
        super().__init__(message)
        self.report = report


def build(problem: Problem, formulation: Formulation, method: Method, ctx: Context) -> Candidate:
    """Write the first runnable candidate for `method` from the reviewed formulation. 'Runnable' means:
    passes fora.safety.check, and on the first (smallest) public case finishes in time and writes a
    JSON object with a numeric objective_value (statuses ok or infeasible). Crash / timeout / no output /
    invalid output are A2's own to repair (up to settings.budget["repairs"]); an infeasible verdict is
    left for A5's first-run review. Candidate.origin "A2", .mapping requirement -> component, .uses_mip,
    .exports_model, .formulation_version. Saves a2/candidate-<id>.json."""
    raise NotImplementedError


def repair(problem: Problem, formulation: Formulation, candidate: Candidate, review: Review, ctx: Context,
           report: Report | None = None) -> Candidate:
    """Fix the implementation per A5's feedback for A2 (raw decisions, variable domains, decoding,
    serialization, deadline). Returns a new runnable candidate (parent = candidate.id)."""
    raise NotImplementedError


def integrate(problem: Problem, solver: Candidate, strengthening: str, ctx: Context) -> tuple[Candidate | None, str]:
    """Combine an evolved solver (A3) with an A4 strengthening module. Compatible when the solver exports
    the model (export_model/to_variables), calls separate() at the root and its variable names match the
    names the module uses (checked by running the module on the solver's exported model of the first
    public case). Returns (Candidate(origin "A2+A4", strengthening=module), reason) or (None, reason)."""
    raise NotImplementedError
