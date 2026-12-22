"""Generate independent evaluation cases and validate them in the starter sandbox."""

import json
import math
from random import Random

from frontieror.checker import run_checker
from frontieror.checks import check_solution, is_objective
from frontieror.constants import MAX_SOLUTION_BYTES
from frontieror.data import Instance
from frontieror.run import Workspace, run_docker

from policy import Rejected, VerificationUnavailable, digest, executable, model_source

STRESS_TARGET_CAP = 15000
SPLITS = {
    "train": ("tiny", "random", "boundary", "medium", "adversarial", "stress"),
    "select": ("random", "adversarial", "stress"),
    "blind": ("boundary", "stress"),
}
EXAM = {
    "select": ("random", "medium", "random-2", "adversarial", "stress"),
    "blind": SPLITS["blind"],
}
VARIATION = """
The request also has a profile with size, density, tightness and difficulty.
Interpret them through the published constraints. Vary real dimensions, sparsity,
slack and interactions independently when meaningful. Preserve the input schema
and a provably feasible witness. Do not add metadata or seed fields to force uniqueness.
For fixed dimensions, respect their limits and increase difficulty through the values
and interactions instead. For variable dimensions, aim well above the requested floor.
"""


def profile(kind, rng):
    hard = kind in {"boundary", "adversarial", "stress"}
    return {
        "size": {"tiny": "small", "medium": "medium", "stress": "large"}.get(
            kind, rng.choice(["small", "medium", "large"])
        ),
        "density": rng.choice(["sparse", "typical", "dense"]),
        "tightness": "tight" if hard else rng.choice(["loose", "typical", "tight"]),
        "difficulty": "hard" if hard else "ordinary",
    }


GENERATOR = """
Write a deterministic synthetic instance generator. Its solve argument is a request
dict with seed (integer), kind and target (a constraint ID). Use random.Random(seed).
Return {"instance": <valid new instance>, "witness": <valid feasible solution>,
"invalid": <schema-valid solution violating a real feasibility constraint>}.
Build a feasible assignment first. Compute both objectives honestly. Validate all
generated dimensions, IDs, domains and degenerate cases before returning them. Never rely on
an incorrect objective or a parser failure to invalidate a solution. Use one simple,
unambiguous violation of a primary numerical constraint for every negative probe,
such as exceeding a capacity by a large margin. Avoid relying on order, symmetry,
redundant fields or optional conventions. Target the requested constraint in the
instance design only. Use distinct, nondegenerate entities and positive quantities
unless the statement requires otherwise. Vary the data with the seed even for small cases.
Exercise each objective term in feasible witnesses across the suite. Where meaningful
use non-unit quantities with nonzero costs so that missing factors change the objective.
Support tiny (solve exactly when tractable), random, boundary, medium, adversarial
(rare indispensable choices, disconnected components, interacting constraints),
and stress. Requests include min_entries, a lower bound on the total count of
scalar JSON values in the instance. Scale real dimensions, never pad data.
Make medium substantially larger than tiny and stress larger than medium.
Exercise costly dimensions beyond small public samples. Keep the entire JSON under 16 MB.
"""

VALIDATOR = """
Write an independent constraint checker. Its solve argument is a dict with keys
instance and solution. Recompute the objective from the decisions. Check every
constraint, including consistency of redundant representations. Return exactly
{"violations": [<IDs of violated constraints>], "objective_value": <recomputed number>}.
For infeasible decisions the objective may be null. Accept any feasible solution,
regardless of quality. Never trust the claimed objective. Do not solve the problem.
"""


def save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")))


def auxiliary(folder, code, payload, image):
    """Treat helper programs exactly like untrusted solvers. Never import them."""
    if not image.pull:
        raise VerificationUnavailable("Missing helper Docker image")
    algorithm = folder / "algorithm"
    algorithm.mkdir(parents=True)
    (algorithm / "solve.py").write_bytes(executable(code))
    request = folder / "request.json"
    save(request, payload)
    with Workspace.create(folder / "sandbox", algorithm, request) as work:
        outcome = run_docker(work, "evaluation", 10, image.pull, None)
        path = work.output
        if (
            outcome.status != "ok"
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_size > MAX_SOLUTION_BYTES
        ):
            if any(f"code {n}" in outcome.message for n in (125, 126, 127)):
                raise VerificationUnavailable("Docker helper could not start")
            detail = outcome.log[-400:] if outcome.status == "crash" else ""
            raise Rejected(
                f"Helper failed to return bounded JSON ({outcome.status}). Diagnostic data: {detail!r}"
            )
        try:
            answer = json.loads(path.read_bytes())
            if not isinstance(answer, dict):
                raise Rejected("Expected a JSON object from helper")
            save(folder / "answer.json", answer)
        except (ValueError, RecursionError) as exc:
            raise Rejected("Malformed helper result") from exc
    return answer


def consistent(actual, expected):
    return is_objective(actual) and math.isclose(
        actual, expected, rel_tol=1e-9, abs_tol=1e-8
    )


def official(problem, image, folder, case, solution, valid):
    if not image.checker_pull:
        raise VerificationUnavailable("Missing published checker image")
    check = check_solution(solution, problem.solution_json_schema)
    if check.status != "ok":
        raise Rejected(
            f"Probe solution does not conform to the published schema. {check.message[:350]}"
        )
    path = folder / ("witness.json" if valid else "invalid.json")
    save(path, solution)
    if path.stat().st_size > MAX_SOLUTION_BYTES:
        raise Rejected("Oversized probe solution")
    verdict = run_checker(
        folder / (path.stem + "-checker"),
        problem.checker,
        case.path,
        path,
        folder / (path.stem + "-verdict.json"),
        python=None,
        image_ref=image.checker_pull,
    )
    if verdict.status not in {"ok", "infeasible"} or verdict.message.startswith(
        "Checker exited with code "
    ):
        raise VerificationUnavailable(
            f"Could not verify {case.name} {path.stem} with the published checker: {verdict.message[:200]}"
        )
    if valid:
        if verdict.status != "ok" or not consistent(verdict.objective, check.objective):
            info = f"Checker rejected generated feasible witness or objective ({case.name})."
            if case.name.startswith("synthetic-train-"):
                info += (
                    f" Recomputed {verdict.objective}, claimed {check.objective}."
                    f" Checker feedback: {verdict.message[:500]!r}."
                    f" Generation request: {(folder / 'request.json').read_text()[:200]}."
                )
            raise Rejected(info)
    elif verdict.status != "infeasible":
        info = (
            "Published checker accepted the negative probe. Use a different, "
            "unambiguous violation of a primary constraint for all negative probes."
        )
        if case.name.startswith("synthetic-train-"):
            info += (
                f" Generation request: {(folder / 'request.json').read_text()[:200]}."
            )
        raise Rejected(info)
    else:
        evidence = folder / (path.stem + "-verdict.json")
        if (
            not evidence.is_file()
            or json.loads(evidence.read_bytes()).get("feasible") is not False
        ):
            raise VerificationUnavailable("Missing explicit negative verdict")


def entry_count(item):
    if isinstance(item, dict):
        return sum(map(entry_count, item.values()))
    if isinstance(item, list):
        return sum(map(entry_count, item))
    return 1


def partition_format(problem):
    """Recognize this exact-cover serialization independently of the problem ID."""
    sample = json.loads(problem.instances[0].path.read_bytes())
    return (
        isinstance(sample, dict)
        and {"dimensions", "constraint_matrix_A", "cost_vector", "has_base_constraints"}
        <= sample.keys()
        and isinstance(sample["constraint_matrix_A"], dict)
        and "columns" in sample["constraint_matrix_A"]
        and all(
            k in problem.solution_schema
            for k in ("selected_rotations", "variable_values")
        )
    )


def build_cases(problem, image, folder, seed, ids, reply, *, stage="full"):
    code = model_source(reply)
    rng = Random(seed)
    kinds_by_split = {
        "full": SPLITS,
        "train": {"train": SPLITS["train"]},
        "exam": EXAM,
    }[stage]
    cases = {split: [] for split in kinds_by_split}
    names = {i.name for i in problem.instances}
    seen = set()
    width = 0
    scalable = False
    for i in problem.instances:
        item = json.loads(i.path.read_bytes())
        seen.add(json.dumps(item, sort_keys=True))
        width = max(width, entry_count(item))
        if isinstance(item, list) or (
            isinstance(item, dict)
            and any(isinstance(v, (list, dict)) for v in item.values())
        ):
            scalable = True
    limit = min(i.time_limit_s for i in problem.instances)
    sizes = {}

    def register(split, name, request, data, directory):
        item = data.get("instance")
        if (
            not isinstance(item, dict)
            or not item
            or not {"witness", "invalid"} <= data.keys()
        ):
            raise Rejected("Incomplete generated case")
        identity = json.dumps(item, sort_keys=True)
        if identity in seen or name in names:
            raise Rejected("Repeated input across public or synthetic cases")
        seen.add(identity)
        names.add(name)
        sizes[name] = entry_count(item)
        minimum = request["min_entries"]
        if sizes[name] < minimum:
            raise Rejected(
                f"Increase real {request['kind']} dimensions. Need at least {minimum} "
                "scalar entries in the instance. Do not add padding."
            )
        path = directory / "instance.json"
        save(path, item)
        # Keep quick feedback for small examples. At stress scale a 10s
        # cutoff can discard a valid solver before the published deadline.
        quick = split == "train" and sizes[name] < STRESS_TARGET_CAP
        case = Instance(name, path, min(10, limit) if quick else limit)
        official(problem, image, directory, case, data["witness"], True)
        official(problem, image, directory, case, data["invalid"], False)
        cases[split].append(case)

    index = 0
    for split, kinds in kinds_by_split.items():
        for label in kinds:
            name = f"synthetic-{split}-{label}"
            kind = "random" if label == "random-2" else label
            if name in names:
                raise Rejected("Synthetic name collides with a public case")
            minimum = 0
            if scalable and kind == "medium":
                minimum = max(64, sizes.get("synthetic-train-tiny", 0) + 1)
                if stage != "full":
                    minimum = min(minimum, width)
            if scalable and kind == "stress":
                medium = sizes[
                    "synthetic-select-medium"
                    if stage == "exam"
                    else "synthetic-train-medium"
                ]
                # Nested data can be a fixed-size record. Demand a size
                # already demonstrated, then vary difficulty independently.
                floor = min(width, STRESS_TARGET_CAP)
                minimum = (
                    max(512, floor, medium + 1)
                    if stage == "full"
                    else max(floor, medium)
                )
            request = {
                "seed": rng.getrandbits(63),
                "kind": kind,
                "target": ids[index % len(ids)],
                "min_entries": minimum,
            }
            if stage != "full":
                request["profile"] = profile(kind, rng)
            index += 1
            directory = folder / name
            data = auxiliary(directory, code, request, image)
            register(split, name, request, data, directory)
    if stage == "full" and partition_format(problem):
        from crew import labeled_solution, partition_probes

        for split, kind, (item, selected) in partition_probes(rng):
            name = f"synthetic-{split}-{kind}"
            directory = folder / name
            directory.mkdir()
            request = {"kind": kind, "min_entries": 0}
            save(directory / "request.json", request)
            data = {
                "instance": item,
                "witness": labeled_solution(item, selected),
                "invalid": labeled_solution(item, selected[1:]),
            }
            try:
                register(split, name, request, data, directory)
            except Rejected as exc:
                raise VerificationUnavailable(
                    "Invalid structural development probe"
                ) from exc
    save(folder / "case-sizes.json", sizes)
    return cases


class Validator:
    def __init__(self, reply, image, ids):
        self.code = model_source(reply)
        self.image = image
        self.ids = set(ids)

    def check(self, folder, case, solution, expected):
        data = {"instance": json.loads(case.path.read_bytes()), "solution": solution}
        verdict = auxiliary(folder, self.code, data, self.image)
        violations = verdict.get("violations")
        if (
            not isinstance(violations, list)
            or any(not isinstance(v, str) or v not in self.ids for v in violations)
            or bool(violations) != (expected is None)
            or (
                expected is not None
                and not consistent(verdict.get("objective_value"), expected)
            )
        ):
            issue = "Independent validator disagrees with published checker"
            if case.name.startswith("synthetic-train-"):
                issue += f". Expected {'infeasible' if expected is None else expected}. Got {str(verdict)[:350]!r}"
            raise Rejected(issue)
        return violations

    def calibrate(self, folder, cases):
        evidence = {}
        for split in cases.values():
            for case in split:
                directory = case.path.parent
                witness = json.loads((directory / "witness.json").read_bytes())
                negative = json.loads((directory / "invalid.json").read_bytes())
                self.check(
                    folder / case.name / "valid",
                    case,
                    witness,
                    witness["objective_value"],
                )
                violations = self.check(
                    folder / case.name / "invalid", case, negative, None
                )
                evidence[case.name] = {
                    "input_sha256": digest(case.path.read_bytes()),
                    "limit": case.time_limit_s,
                    "violations": violations,
                    "witness": witness["objective_value"],
                }
        save(folder / "calibration.json", evidence)
        self.evidence = evidence
        return self

    def verify(self, folder, problem, report):
        """A disagreement after calibration is a verification issue, never model feedback."""
        cases = {i.name: i for i in problem.instances}
        for result in report.results:
            try:
                self.check(
                    folder / result.instance,
                    cases[result.instance],
                    json.loads(result.solution.read_bytes()),
                    result.objective,
                )
            except Rejected as exc:
                raise VerificationUnavailable(
                    f"Independent check failed on {result.instance}"
                ) from exc
