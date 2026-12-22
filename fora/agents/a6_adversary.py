"""A6 - adversarial instance generator (architecture sections 1, 3 "A6 generation and difficulty", 7).

A6 reads only the problem specification (Problem.spec_text(): statement, instance and solution schemas,
limits), the structure of the public instances (never their raw data) and, in the adversarial loop, the run
OUTCOMES of the candidate it challenges (status, objective, witness objective, seconds; never its code). It
never sees A1's formulation, A2's code or the sealed stress sets.

Deliverables (all under the given out_dir, normally <run>/cases/):
  a6/spec.json, a6/detector.py   analyse(): the feature list (schema features from fora.coverage plus the
                                 statement's constraint families, optional fields, structural variations,
                                 value ranges and edge cases) and detect(instance) -> {feature id: bool}
  train/  holdout/               build(): one knob-based generator (contract 2 of fora.instances, role a6),
                                 TRAIN cases (A3/A4 search, A2's feasibility gate) and, only when [data]
                                 a6_holdout lists knobs, a holdout from another seed block (also kind TRAIN),
                                 each case recorded with its knobs and measures (records.json)
  train/scale-k<i>-<seed>.json   scale_cases() (reviewer item P1-b): the SCALE LADDER, TRAIN cases from the same
                                 training generator at representative sizes (medium and large tiers of the size axis,
                                 and the sizes of the registry's regression cases), made before A2's first build so
                                 the solver meets the scale it is judged on (records carry their "tier")
  adversarial/                   challenge(): the incumbent is run on escalating cases (each difficulty axis
                                 raised on its own, then together, then A6's own proposals); cases it fails,
                                 times out on, answers empty or invalid, or ends far from the witness are kept.
                                 Each kept case joins TRAIN and a fresh twin (same knobs, new seed) joins TRAIN as
                                 a repair test ([data.adversary] twins). Bounded by [data.adversary] minutes,
                                 rounds and probes and by A6's call budget.

Dataset hygiene (amendment P0·3): everything A6 makes is training data for A2-A4 diagnostics (kind TRAIN, 0% of
the promotion score). A new seed from a template that defeated the incumbent is a useful repair test, not
independent validation: the scored validation suites come from A5's own generators (fora/agents/a5_checker.py,
fora/suites.py). A case without an accepted witness is feasibility-unknown: it is never counted as a defeat.

CLI (standalone datasets for one problem, e.g. to inspect them or test a released solver):
    starter/.venv/bin/python -m fora.agents.a6_adversary <slug> [--incumbent solve.py] [--out DIR]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

from fora import coverage, engine, feasibility, instances, llm, safety
from fora.types import (CRASH, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK, TIMEOUT, TOO_LARGE, TRAIN,
                        BudgetExceeded, Case, Context, Problem, score)

ROLE = "a6"
KINDS = ("constraint_family", "optional_field", "structural_variation", "value_range", "edge_case")
# seed blocks, disjoint from A5's (fora/agents/a5_checker.py SEED_BLOCKS: 50M-120M)
SEEDS = {"train": 10_000_000, "holdout": 20_000_000, "probe": 30_000_000, "twin": 40_000_000, "scale": 130_000_000}
# The scale ladder (P1-b): size levels of the medium and large tiers (SIZE_MAX ** level x the largest public instance;
# level 1 = the largest realistic instance the generator declares from the statement), and the other axes of every
# scale case (feature-rich, tight, moderately hard: representative, not adversarial).
SCALE_TIERS = (("medium", 0.5), ("large", 1.0))
SCALE_SHAPE = {"density": 0.6, "tightness": 0.85, "hardness": 0.6, "features": "all"}
SCALE_MIN_MULTIPLE = 2.0  # a reference case at most this many times the largest public instance adds no tier
DEFAULT_TRAIN = [
    {"size": 0.0, "density": 0.5, "tightness": 0.5, "hardness": 0.3, "features": "all"},
    {"size": 0.35, "density": 0.8, "tightness": 0.8, "hardness": 0.6, "features": "all"},
    {"size": 0.2, "density": 0.3, "tightness": 0.95, "hardness": 0.5, "features": "none"},
]
DEFAULT_HOLDOUT: list[dict] = []  # [data] a6_holdout: A6's own held-out TRAIN cases (none by default)
# Each probe raises one axis from a common base, then all together (labels name the axis).
LADDER = [
    ("size", {"size": 0.6, "density": 0.5, "tightness": 0.5, "hardness": 0.5}),
    ("size", {"size": 1.0, "density": 0.5, "tightness": 0.5, "hardness": 0.5}),
    ("density", {"size": 0.4, "density": 1.0, "tightness": 0.5, "hardness": 0.5}),
    ("tightness", {"size": 0.4, "density": 0.5, "tightness": 1.0, "hardness": 0.5}),
    ("hardness", {"size": 0.4, "density": 0.5, "tightness": 0.5, "hardness": 1.0}),
    ("all", {"size": 0.8, "density": 1.0, "tightness": 1.0, "hardness": 1.0}),
]
ADVERSARY = {"minutes": 10.0, "rounds": 2, "probes": 4, "keep": 4, "gap": 0.10, "repairs": 2, "twins": True}
FAILED = {CRASH, MEMORY, NO_OUTPUT, INVALID_JSON, TOO_LARGE, INFEASIBLE}
SLEEP_DRIFT_S = 2.0  # wall-clock minus monotonic time over a round's runs above this: the host slept

SYSTEM = ("You are A6, the adversarial instance generator in a team that builds solvers for optimization "
          "problems. You read only the problem's specification and the outcomes of the solvers you challenge, "
          "never their code. Follow the challenge's statement and schemas exactly. Reply in the requested format.")

ANALYSIS_TASK = """# Task: what must the test instances exercise?
From the specification above (the statement is authoritative) list the FEATURES a complete test suite must
exercise. The public instances are only examples: the private test instances may use every legal part of the
input. Cover:
- constraint_family: every family of hard constraints the statement defines, especially OPTIONAL ones ("may
  include", "zero or more", flags, nullable blocks). One feature per family, "active" meaning present and
  non-trivial in the instance.
- optional_field: input fields that are optional, nullable or switchable; the framework found these unused in
  every public instance:
{schema}
- structural_variation: legal shapes the examples do not show (e.g. several resources or bases instead of
  one, empty or singleton sets, disconnected parts, repeated or zero values, ties).
- value_range: legal extremes of the numeric fields (very large or small coefficients, fractional values,
  bounds equal to usage).
- edge_case: anything else a solver could get wrong while the instance stays valid.

Also say how large realistic instances of this problem class get in the published benchmark literature, and
how the four difficulty axes (size, density = choices per element, tightness = slack of binding limits,
hardness = structural difficulty) read for THIS problem.

Reply with exactly two fenced blocks, in this order:
```json
{{"features": [{{"id": "F1", "kind": "constraint_family|optional_field|structural_variation|value_range|edge_case",
                "text": "<what an instance must contain to exercise it>", "statement": "<the statement's words>",
                "required": true}}],
 "realistic_size": "<largest sizes in the literature, in this problem's dimensions>",
 "axes": {{"size": "...", "density": "...", "tightness": "...", "hardness": "..."}}}}
```
```python
def detect(instance: dict) -> dict:
    # {{"F1": bool, ...}}: True when the instance exercises the feature. Standard library only, linear time,
    # never raises (return False for a feature on any doubt), no printing or file access.
    ...
```
Use ids F1, F2, ... (at most 14 features). "required" is true for features every generated dataset must
exercise (all constraint families and optional fields), false for nice-to-have variations."""

ROUND_TASK = """# Task: defeat the solver
Your generator (below) produced the cases in the table, and the current solver ran on each with the full time
limit. You do not see the solver's code, only its outcomes. A case "defeats" the solver when it fails (crash,
invalid or infeasible answer, empty decisions), times out, or ends more than {gap:.0%} worse than the planted
witness. Only cases with an accepted witness count.

{table}

A case solved in a small fraction of the time limit at exactly the witness objective ("too easy") says nothing
about difficulty: the planted solution is probably forced or obvious (unique feasible completion, witness =
cheapest choice per element, an integral relaxation). Bigger files alone rarely help; change the STRUCTURE.

Propose up to {n} new knob settings most likely to defeat the solver. Knobs are LEVELS: size >= 0 maps to
SIZE_MAX ** size times the largest public instance (log scale; 1 = SIZE_MAX, the largest realistic size; above 1
is larger still: there is no size cap, and the solver must still answer any size feasibly in time); density,
tightness and hardness are in [0, 1];
features is "all" or "none". Escalate the axes that hurt it and combine them; avoid settings that only repeat
an outcome you already saw. You may also return a revised generator that adds a NEW difficulty mechanism the
current one lacks (same contract: SIZE_MAX, generate(seed, knobs), a planted witness for every case), for
example: several competing planted solutions with different costs; cheap decoy options that are locally
attractive but cannot be completed feasibly or break a side constraint; no forced decisions; side constraints
(optional families) that cut off the cheapest solutions; costs that do not reveal the witness.

Reply with one ```json block:
{{"probes": [{{"size": 0.9, "density": 1.0, "tightness": 1.0, "hardness": 0.8, "features": "all"}}],
 "why": "<the weakness you are targeting>"}}
and, only if you revise the generator, one ```python block with the complete module."""


class Unavailable(RuntimeError):
    """No valid model reply (budget spent, model failure or malformed replies)."""


@dataclasses.dataclass
class Spec:
    features: list[dict]  # schema features (S<k>) + statement features (F<k>)
    detector: str = ""  # A6's detect(instance) source ("" when the analysis failed)
    realistic_size: str = ""
    axes: dict = dataclasses.field(default_factory=dict)
    notes: list[str] = dataclasses.field(default_factory=list)

    def feature_text(self) -> str:
        return "\n".join(f"- {f['id']} [{f.get('kind')}]: {str(f.get('text'))[:300]}" for f in self.features) \
            or "(none listed)"

    def guidance(self) -> str:
        lines = [f"- {axis}: {str(self.axes[axis])[:400]}" for axis in instances.AXES if self.axes.get(axis)]
        if self.realistic_size:
            lines.insert(0, f"- realistic sizes in the literature: {self.realistic_size[:400]}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# ------------------------------------------------------------------------------------------- settings


def settings(ctx: Context) -> dict:
    data = ctx.settings.data or {}
    out = dict(ADVERSARY) | dict(data.get("adversary") or {})
    out["train"] = list(data.get("train") or DEFAULT_TRAIN)
    out["holdout"] = list(data.get("a6_holdout") or DEFAULT_HOLDOUT)
    return out


def _ask(ctx: Context, role: str, messages: list[dict], parse, reasks: int = 1, deadline: float | None = None):
    messages = list(messages)
    error = ""
    for _ in range(reasks + 1):
        if deadline is not None and time.time() >= deadline:
            raise Unavailable("the adversarial loop's time is spent")
        try:
            reply = ctx.ask(role, messages, **({"deadline": deadline} if deadline is not None else {}))
        except BudgetExceeded as failure:
            if ctx.budget.remaining_s() <= 0:
                raise
            raise Unavailable(str(failure)) from failure
        except llm.LLMError as failure:
            raise Unavailable(f"{type(failure).__name__}: {str(failure)[:300]}") from failure
        try:
            return parse(reply)
        except (ValueError, TypeError, KeyError, AttributeError) as failure:
            error = str(failure)[:1000]
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"Your reply was rejected: {error}\nReply again, complete, in "
                                                     "exactly the requested format."}]
    raise Unavailable(f"no valid reply: {error}")


def _python_blocks(text: str) -> list[str]:
    return [body for lang, body in llm.blocks(text) if lang in ("python", "py", "python3")]


# ------------------------------------------------------------------------------------------- analysis


def analyse(problem: Problem, ctx: Context, *, out_dir: Path) -> Spec:
    """Feature list and detector from the specification (one a6:analysis call, one re-ask). Falls back to the
    schema features alone when no valid reply is obtained."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = coverage.schema_features(problem)
    stats, _largest = instances._public_blocks(problem)
    prompt = (f"{problem.spec_text()}\n## Public instances: structure only\n{stats}\n\n"
              + ANALYSIS_TASK.format(schema=coverage.schema_text(schema)))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    def parse(reply: str) -> tuple[dict, str]:
        data = llm.extract_json(reply)
        found = data.get("features")
        if not isinstance(found, list) or not found:
            raise ValueError('"features" must be a non-empty list')
        code = next(iter(_python_blocks(reply)), "")
        if not code:
            raise ValueError("the reply has no ```python block defining detect(instance)")
        try:
            safety.check(code, entry="detect", arity=1)
        except safety.Unsafe as error:
            raise ValueError(f"the detector is rejected: {error}") from None
        return data, code

    spec = Spec(features=list(schema))
    try:
        data, code = _ask(ctx, f"{ROLE}:analysis", messages, parse)
    except Unavailable as error:
        spec.notes.append(f"analysis unavailable ({str(error)[:300]}): schema features only")
    else:
        seen = {f["id"] for f in schema}
        for index, item in enumerate(data["features"][:14], 1):
            if not isinstance(item, dict):
                continue
            fid = str(item.get("id") or f"F{index}")
            if fid in seen or not fid.startswith("F"):
                fid = f"F{index}"
            seen.add(fid)
            kind = str(item.get("kind", "edge_case"))
            spec.features.append({"id": fid, "kind": kind if kind in KINDS else "edge_case",
                                  "text": str(item.get("text", ""))[:400], "statement": str(item.get("statement", ""))[:300],
                                  "required": bool(item.get("required", kind in coverage.REQUIRED_KINDS)),
                                  "source": "statement"})
        spec.detector = code
        spec.realistic_size = str(data.get("realistic_size", ""))[:600]
        spec.axes = {k: str(v)[:600] for k, v in (data.get("axes") or {}).items() if k in instances.AXES}
        public = coverage.measure(problem, ctx, list(problem.public), schema=schema, detector=code)
        claimed = sorted({fid for row in public.values() for fid, hit in (row.get("detected") or {}).items() if hit})
        if claimed:
            spec.notes.append(f"the detector finds {claimed} already exercised by the public instances")
        errors = sorted({row["error"][:200] for row in public.values() if row.get("error")})
        if errors:
            spec.notes.append(f"the detector failed on public instances: {errors[:2]}")
    (out_dir / "spec.json").write_text(json.dumps(spec.to_dict(), indent=2))
    if spec.detector:
        (out_dir / "detector.py").write_text(spec.detector)
    ctx.log(f"A6: {len(spec.features)} features ({sum(f['source'] == 'schema' for f in spec.features)} from the schema)")
    return spec


# -------------------------------------------------------------------------------------------- datasets


def load_spec(folder: Path) -> Spec | None:
    """The Spec analyse() saved in `folder` (spec.json), or None."""
    path = Path(folder) / "spec.json"
    try:
        data = json.loads(path.read_text())
        return Spec(**{k: v for k, v in data.items() if k in {f.name for f in dataclasses.fields(Spec)}})
    except (OSError, ValueError, TypeError):
        return None


def build(problem: Problem, ctx: Context, *, out_dir: Path, seed: int, incumbent: str | None = None,
          spec: Spec | None = None, existing: dict | None = None) -> dict:
    """The full A6 stage: analysis, generator, TRAIN (and the optional holdout), then the adversarial loop against
    the incumbent's composed source (run by the engine, never shown to A6). Returns
        {"spec", "generator", "train": [Case], "holdout": [Case], "validation": [] (always empty: A6 makes no
         scored case), "adversarial": {...}, "records", "seconds"}
    Every case is of kind TRAIN. Raises instances.GeneratorFailed when no usable generator is obtained.

    `existing` = {"train": [Case], "holdout": [Case]}: datasets this run made earlier (the baseline phase
    builds them before C1 for A2's feasibility gate). They are reused with the generator saved in
    <out_dir>/train/generator.py and the spec in <out_dir>/a6/spec.json, so only the adversarial loop runs
    (no analysis or generator call)."""
    start = time.time()
    out_dir = Path(out_dir)
    cfg = settings(ctx)
    train_dir, holdout_dir = out_dir / "train", out_dir / "holdout"
    saved = train_dir / "generator.py"
    if existing is not None and existing.get("train") and saved.is_file():
        spec = spec or load_spec(out_dir / "a6") or Spec(features=list(coverage.schema_features(problem)))
        code = saved.read_text()
        train, holdout = list(existing["train"]), list(existing.get("holdout") or [])
        ctx.log(f"A6: reusing {len(train)} train and {len(holdout)} holdout case(s) made earlier in this run")
    else:
        spec = spec or analyse(problem, ctx, out_dir=out_dir / "a6")

        def assess(cases: list[Case]) -> list[str]:
            return coverage.gaps_for(problem, ctx, cases, [f for f in spec.features if f["source"] == "statement"],
                                     spec.detector or None)

        train = instances.make(problem, ctx, role=ROLE, kind=TRAIN, knobs=cfg["train"], out_dir=train_dir,
                               seed=SEEDS["train"] + seed, repairs=int(cfg.get("repairs", 2)),
                               purpose=("diverse, realistic training instances that exercise every optional feature "
                                        "and span the four difficulty axes"),
                               features=spec.feature_text(), guidance=spec.guidance(), assess=assess, prefix="train")
        code = saved.read_text()
        holdout = []
        if cfg["holdout"]:
            holdout, problems = instances.generate(problem, code, ctx, kind=TRAIN, knobs=cfg["holdout"],
                                                   out_dir=holdout_dir, seed=SEEDS["holdout"] + seed,
                                                   prefix="holdout")
            if problems:
                ctx.log(f"A6: holdout generation problems: {problems[:3]}")
    built = {"spec": spec, "generator": code, "train": list(train), "holdout": list(holdout), "validation": [],
             "adversarial": {"train": [], "twins": [], "validation": [], "rows": [], "skipped": "no incumbent"}}
    if incumbent:
        built["adversarial"] = challenge(problem, ctx, spec, code, incumbent, out_dir=out_dir / "adversarial", seed=seed)
        built["generator"] = built["adversarial"].get("generator") or code
    built["records"] = instances.records(train_dir) | instances.records(holdout_dir) \
        | instances.records(out_dir / "adversarial")
    built["seconds"] = round(time.time() - start, 1)
    return built


# ----------------------------------------------------------------------------------- scale ladder (P1-b)


def _compact_bytes(path) -> int | None:
    """Bytes of an instance as compact JSON (the measure fora.instances sizes the public instances by)."""
    try:
        return len(json.dumps(json.loads(Path(path).read_text()), separators=(",", ":")))
    except (OSError, ValueError):
        return None


def scale_targets(problem: Problem, references: list[Case] = (), *, regression_tiers: int = 2) -> list[dict]:
    """The representative sizes TRAIN must reach before A2 builds (reviewer item P1-b), as knob entries
    [{"tier", "levels", "why"}]:
      - "medium" and "large": size levels SCALE_TIERS of the training generator's own size axis. Level 1 is SIZE_MAX,
        the largest realistic instance the generator declares from the statement (its stated ranges and the
        benchmark literature); 0.5 is its geometric midpoint with the largest public instance (level 0);
      - "regression": the sizes of the `references` (the registry's regression cases: the large, tight instances
        earlier solvers failed), as explicit multiples of the largest public instance (compact JSON bytes), the
        largest and the median when they differ by more than 2x, at most `regression_tiers` of them; cases at most
        SCALE_MIN_MULTIPLE times the largest public instance add nothing.
    Only sizes are taken from the references, never their content: the cases are drawn from A6's training generator
    (lineage TRAIN), so they stay disjoint from A5's validation and final generators (fora.suites)."""
    publics = [b for b in (_compact_bytes(c.path) for c in problem.public) if b]
    largest = max(publics, default=0)
    targets = [{"tier": name, "levels": {"size": level, **SCALE_SHAPE},
                "why": f"size level {level:g} of the training generator (level 1 = its SIZE_MAX, the largest realistic "
                       "instance of the statement)"} for name, level in SCALE_TIERS]
    if not largest or regression_tiers <= 0:
        return targets
    sized = []
    for case in references or []:
        size = _compact_bytes(case.path)
        if size and size / largest > SCALE_MIN_MULTIPLE:
            sized.append((size / largest, case.name))
    sized.sort()
    picks = []
    if sized:
        picks.append(sized[-1])
        median = sized[(len(sized) - 1) // 2]
        if median[0] * 2 < sized[-1][0]:
            picks.append(median)
    for multiple, name in picks[:regression_tiers]:
        rounded = float(f"{multiple:.3g}")
        names = [n for m, n in sized if m >= rounded / 1.5 and m <= rounded * 1.5][:4]
        targets.append({"tier": "regression", "levels": {"size": 1.0, "multiple": rounded, **SCALE_SHAPE},
                        "why": f"the size of registry regression case(s) {names or [name]} (about {rounded:g} x the "
                               "largest public instance)"})
    return targets


def scale_cases(problem: Problem, ctx: Context, *, out_dir: Path, seed: int, targets: list[dict]) \
        -> tuple[list[Case], list[str]]:
    """The scale ladder's TRAIN cases (P1-b): the saved training generator (<out_dir>/train/generator.py; no model
    call) run at every target's levels, named scale-k<i>-<seed>, written beside the train cases with their planted
    witnesses checked by the published checker (fora.instances.generate: no size cap; a witness the checker cannot
    judge within its limits is dropped). Each record carries its "tier" and "why". Returns (cases, problems); no
    generator or no target: ([], [why])."""
    out_dir = Path(out_dir)
    train_dir = out_dir / "train"
    saved = train_dir / "generator.py"
    if not targets:
        return [], ["no scale target"]
    if not saved.is_file():
        return [], ["no training generator was saved (train/generator.py): the scale ladder needs A6's generator"]
    first = SEEDS["scale"] + seed
    cases, problems = instances.generate(problem, saved.read_text(), ctx, kind=TRAIN, out_dir=train_dir, seed=first,
                                         knobs=[t["levels"] for t in targets], prefix="scale")
    names = {instances._knob_name("scale", i, first + i): t for i, t in enumerate(targets)}
    found = instances.records(train_dir)
    notes = {name: dict(found[name]) | {"tier": t["tier"], "why": t["why"]} for name, t in names.items() if name in found}
    if notes:
        instances._merge_records(train_dir, notes)
    return cases, problems


# --------------------------------------------------------------------------------------- adversarial


def _empty(solution: str | None, reference: str | None = None) -> bool:
    """A solution whose decisions are all empty, null or zero (objective_value aside), or near-empty against a
    known solution of the same instance (fora.feasibility); an unreadable or missing file counts as empty."""
    if not solution or not Path(solution).is_file():
        return True
    info = feasibility.emptiness(solution, reference)
    return not info["readable"] or info["empty"] or info["near_empty"]


def classify(problem: Problem, case: Case, result, gap: float) -> dict:
    """One probe's outcome. A defeat needs an accepted witness (otherwise the instance may be infeasible).
    `defeat` is "empty" | "failed" | "timeout" (feasibility defeats: the instance is feasible and the answer
    scores 0) or "gap" (quality only); `class` is the fora.feasibility failure class."""
    expected = case.expected or {}
    witness = expected.get("feasible") is True
    target = expected.get("witness_objective")
    row = {"case": case.name, "witness": witness, "witness_objective": target, "status": result.status,
           "objective": result.objective, "seconds": result.seconds, "limit": result.limit,
           "message": (result.message or "").splitlines()[-1][:160] if result.message else "", "score": None,
           "defeat": None, "empty": False, "class": None}
    if result.ok and isinstance(target, (int, float)) and result.objective is not None:
        row["score"] = round(score(result.objective, float(target), problem.direction), 4)
    if not result.ok:
        row["empty"] = _empty(result.solution, expected.get("witness"))
    if not witness:
        return row
    row["class"] = feasibility.classify(result, case, direction=problem.direction, gap=gap)["class"]
    if result.status == TIMEOUT:
        row["defeat"] = "timeout"
    elif result.status != OK:
        row["defeat"] = "empty" if row["empty"] and result.status in FAILED else "failed"
    elif _empty(result.solution, expected.get("witness")):
        row["empty"] = True
        if row["score"] is not None and row["score"] < 1 - gap:
            row["defeat"] = "empty"
    elif row["score"] is not None and row["score"] < 1 - gap:
        row["defeat"] = "gap"
    return row


FEASIBILITY_DEFEATS = ("empty", "failed", "timeout")  # the answer scores 0 on a feasible instance


def _table(rows: list[dict]) -> str:
    head = "| # | axis | size | density | tightness | hardness | features | x largest public | witness obj | status | objective | score | s/limit | outcome |"
    lines = [head, "|" + "---|" * 14]
    for i, r in enumerate(rows, 1):
        k = r.get("knobs") or {}
        lv = r.get("levels") or {}
        lines.append(
            f"| {i} | {r.get('axis', '')} | {lv.get('size', '?')} ({k.get('size', '?')}x) | {lv.get('density', '?')} | "
            f"{lv.get('tightness', '?')} | {lv.get('hardness', '?')} | {lv.get('features', '')} | "
            f"{r.get('ratio', '?')} | {r.get('witness_objective')} | {r['status']} | {r.get('objective')} | "
            f"{r.get('score')} | {r.get('seconds')}/{r.get('limit')} | {_outcome(r)}"
            + (f": {r['message'][:80]}" if r.get("message") and r["status"] != OK else "") + " |")
    return "\n".join(lines)


def _outcome(row: dict) -> str:
    if row.get("defeat"):
        return row["defeat"]
    if not row.get("witness"):
        return "no witness (not counted)"
    if row.get("status") == OK and (row.get("score") or 0) >= 0.999 and (row.get("seconds") or 0) < 0.1 * (row.get("limit") or 1):
        return "too easy: witness objective reached quickly"
    return "held"


def _probe_levels(items) -> list[tuple[str, dict]]:
    out = []
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict):
            levels = instances._levels(item)
            levels["features"] = levels["features"] if levels["features"] in ("all", "none") or \
                isinstance(levels["features"], list) else "all"
            out.append(("a6", levels))
    return out


def challenge(problem: Problem, ctx: Context, spec: Spec, code: str, incumbent: str, *, out_dir: Path,
              seed: int) -> dict:
    """The adversarial loop: the fixed LADDER, then up to `rounds` A6-guided rounds, within `minutes`.
    Returns {"train": [Case], "twins": [Case], "validation": [] (A6 makes no scored case), "rows": [...],
    "generator": code, "minutes", "calls"}; every case is of kind TRAIN."""
    cfg = settings(ctx)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    stop = start + 60.0 * float(cfg["minutes"])
    if math.isfinite(ctx.budget.remaining_s()):
        stop = min(stop, time.time() + ctx.budget.remaining_s())
    calls_before = ctx.budget.used.get(ROLE, 0)
    limit = instances._public_limit(problem)
    gap = float(cfg["gap"])
    rows: list[dict] = []
    cases_by_name: dict[str, Case] = {}
    probes = [(axis, dict(levels, features="all")) for axis, levels in LADDER]
    current = code
    notes = []
    reference = max(1, _public_entities(problem, ctx))
    for round_index in range(int(cfg["rounds"]) + 1):
        if not probes:
            break
        per_case = limit + 20.0  # run + generation and checking
        room = int((stop - time.time()) // max(1.0, per_case / max(1, ctx.workers)))
        if room <= 0:
            notes.append(f"round {round_index}: no time left")
            break
        probes = probes[:room]
        folder = out_dir / f"round{round_index}"
        made, problems = instances.generate(problem, current, ctx, kind="adversarial", knobs=[p for _, p in probes],
                                            out_dir=folder, seed=SEEDS["probe"] + seed + 1000 * round_index,
                                            prefix=f"adv{round_index}",
                                            timeout=max(30.0, min(stop - time.time(), 60.0 + 45.0 * len(probes))))
        if problems:
            notes.append(f"round {round_index} generation: {problems[:3]}")
        records = instances.records(folder)
        wall, mono = time.time(), time.monotonic()
        report = engine.evaluate(incumbent, made, slug=problem.slug, python=ctx.python, checker=problem.checker,
                                 workers=ctx.workers, keep=folder / "runs") if made else None
        slept = _slept(wall, mono)
        measured = coverage.measure(problem, ctx, made, schema=[]) if made else {}
        for case, result in zip(made, report.results if report else []):
            row = classify(problem, case, result, gap)
            rec = records.get(case.name, {})
            axis, levels = _probe_of(case.name, probes)
            row.update(axis=axis, levels=levels, knobs=rec.get("knobs"), measures=rec.get("measures"),
                       ratio=round(measured.get(case.name, {}).get("entities", 0) / reference, 2), round=round_index)
            if slept > SLEEP_DRIFT_S:  # solvers saw the sleep as elapsed time: their outcomes say nothing
                row.update(defeat=None, suspect=f"the host slept {slept:.0f} s during this round's runs")
            rows.append(row)
            cases_by_name[case.name] = case
        if slept > SLEEP_DRIFT_S:
            notes.append(f"round {round_index}: the host slept {slept:.0f} s during the runs; outcomes not counted")
        ctx.log(f"A6: adversarial round {round_index}: {len(made)} probe(s), "
                f"{sum(1 for r in rows if r.get('round') == round_index and r['defeat'])} defeat(s)")
        if round_index >= int(cfg["rounds"]):
            break
        if stop - time.time() < limit + 120:  # an A6 reply plus at least one probe run must fit in the loop's time
            notes.append(f"round {round_index + 1}: not enough time left in the loop")
            break
        try:
            # The model call ends with the loop: a slow or hanging endpoint cannot stretch its wall clock.
            probes, revised = _next_round(problem, ctx, current, rows, int(cfg["probes"]), gap,
                                          deadline=stop - (limit + 30))
        except Unavailable as error:
            notes.append(f"A6 round {round_index + 1} unavailable: {str(error)[:200]}")
            break
        if revised:
            current, why = _adopt(problem, ctx, current, revised, out_dir / f"check{round_index + 1}", seed)
            notes.append(why)
    kept = _keep(rows, int(cfg["keep"]))
    train, twins = _twins(problem, ctx, current, [cases_by_name[r["case"]] for r in kept], kept, out_dir, seed,
                          twin=bool(cfg.get("twins", True)))
    record = {"rows": rows, "kept": [r["case"] for r in kept], "train": [c.name for c in train],
              "twins": [c.name for c in twins], "notes": notes,
              "minutes": round((time.time() - start) / 60, 2), "calls": ctx.budget.used.get(ROLE, 0) - calls_before,
              "generator_revised": current != code}
    (out_dir / "adversarial.json").write_text(json.dumps(record, indent=2, default=str))
    if current != code:
        (out_dir / "generator.py").write_text(current)
    ctx.log(f"A6: adversarial loop kept {len(kept)} defeating case(s) of {len(rows)} in {record['minutes']} min")
    return {"train": train, "twins": twins, "validation": [], "rows": rows, "generator": current, "notes": notes,
            "minutes": record["minutes"], "calls": record["calls"]}


def _slept(wall: float, mono: float) -> float:
    """Seconds the host was suspended since (wall, mono): wall-clock time advances during a sleep, the monotonic
    clock (the engine's timers) does not, while solvers read the wall clock for their deadlines."""
    return (time.time() - wall) - (time.monotonic() - mono)


def _probe_of(name: str, probes) -> tuple[str, dict]:
    """The probe that made a case: names are f"{prefix}-k{index}-{seed}" (fora.instances)."""
    try:
        return probes[int(name.rsplit("-k", 1)[1].split("-")[0])]
    except (IndexError, ValueError):
        return "?", {}


def _public_entities(problem: Problem, ctx: Context) -> int:
    rows = coverage.measure(problem, ctx, list(problem.public), schema=[])
    return max((r.get("entities", 0) for r in rows.values()), default=0)


def _next_round(problem: Problem, ctx: Context, code: str, rows: list[dict], n: int, gap: float,
                deadline: float | None = None):
    shown = [{k: v for k, v in r.items() if k != "measures"} for r in rows][-24:]
    prompt = (f"{problem.spec_text()}\n## Your generator\n```python\n{code.rstrip()}\n```\n\n"
              + ROUND_TASK.format(gap=gap, table=_table(shown), n=n))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    def parse(reply: str):
        data = llm.extract_json(reply)
        probes = _probe_levels(data.get("probes"))[:n]
        if not probes:
            raise ValueError('"probes" must list at least one knob setting')
        revised = next(iter(_python_blocks(reply)), None)
        return probes, revised

    return _ask(ctx, f"{ROLE}:adversary", messages, parse, deadline=deadline)


def _adopt(problem: Problem, ctx: Context, current: str, revised: str, folder: Path, seed: int) -> tuple[str, str]:
    """A revised generator replaces the current one only if it passes the safety filter and generates
    witnessed cases at a base setting."""
    try:
        safety.check(revised, entry="generate", arity=2)
    except safety.Unsafe as error:
        return current, f"revised generator rejected: {str(error)[:200]}"
    made, problems = instances.generate(problem, revised, ctx, kind="adversarial", out_dir=folder,
                                        knobs=[{"size": 0.3, "density": 0.5, "tightness": 0.7, "hardness": 0.7}],
                                        seed=SEEDS["probe"] + seed + 900_000, prefix="check", timeout=90)
    if not made or not all((c.expected or {}).get("feasible") for c in made):
        return current, f"revised generator not adopted: {(problems or ['no witnessed case'])[:2]}"
    return revised, "revised generator adopted"


def _keep(rows: list[dict], keep: int) -> list[dict]:
    """The strongest defeats, diverse over axes: failures before gaps, worst score first."""
    order = {"failed": 0, "empty": 0, "timeout": 1, "gap": 2}
    defeats = sorted((r for r in rows if r.get("defeat")),
                     key=lambda r: (order.get(r["defeat"], 3), r["score"] if r["score"] is not None else -1))
    kept, per_axis = [], {}
    cap = max(1, math.ceil(keep / 2))
    for row in defeats:
        if len(kept) >= keep:
            break
        if per_axis.get(row.get("axis"), 0) >= cap:
            continue
        per_axis[row.get("axis")] = per_axis.get(row.get("axis"), 0) + 1
        kept.append(row)
    return kept


def _twins(problem: Problem, ctx: Context, code: str, cases: list[Case], rows: list[dict], out_dir: Path,
           seed: int, twin: bool = True) -> tuple[list[Case], list[Case]]:
    """Kept defeats join TRAIN (renamed adv-train-*). A fresh twin of each (same knobs, new seed, adv-twin-*) is a
    repair test from the same failed template: kind TRAIN as well, never validation (amendment section 3)."""
    if not cases:
        return [], []
    folder = out_dir / "kept"
    folder.mkdir(parents=True, exist_ok=True)
    train = []
    source = {}
    for case, row in zip(cases, rows):
        name = f"adv-train-{case.name}"
        target = folder / f"{name}.json"
        target.write_bytes(Path(case.path).read_bytes())
        expected = dict(case.expected or {})
        if expected.get("witness") and Path(expected["witness"]).is_file():
            witness = folder / "witness" / f"{name}.json"
            witness.parent.mkdir(parents=True, exist_ok=True)
            witness.write_bytes(Path(expected["witness"]).read_bytes())
            expected["witness"] = str(witness.resolve())
        expected["why"] = f"A6 adversarial case ({row['defeat']} by the incumbent); " + str(expected.get("why", ""))
        expected["defeat"] = row["defeat"]
        expected["class"] = row.get("class")
        train.append(dataclasses.replace(case, name=name, path=str(target.resolve()), kind=TRAIN, expected=expected))
        source[name] = row
    instances._merge_records(out_dir, {c.name: {"levels": source[c.name].get("levels"), "knobs": source[c.name].get("knobs"),
                                                "measures": source[c.name].get("measures"), "defeat": source[c.name]["defeat"],
                                                "witness": True} for c in train})
    if not twin:
        return train, []
    made, problems = instances.generate(problem, code, ctx, kind=TRAIN, out_dir=out_dir / "twins",
                                        knobs=[r["levels"] for r in rows], seed=SEEDS["twin"] + seed,
                                        prefix="adv-twin")
    if problems:
        ctx.log(f"A6: twin generation problems: {problems[:2]}")
    twins = [c for c in made if (c.expected or {}).get("feasible") is True]
    instances._merge_records(out_dir, instances.records(out_dir / "twins"))
    return train, twins


# ---------------------------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    from fora import coordinator
    from fora.types import digest

    parser = argparse.ArgumentParser(prog="python -m fora.agents.a6_adversary", description=__doc__.split("\n")[0])
    parser.add_argument("slug")
    parser.add_argument("--incumbent", help="a composed solve.py to challenge (run only, never shown to A6)")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE")
    args = parser.parse_args(argv)
    problem, ctx = coordinator.build_context(args.slug, "baseline", run_id=args.run_id or f"a6-{time.strftime('%Y%m%d-%H%M%S')}",
                                             sets=args.set)
    seed = int(digest(f"{problem.slug}/{ctx.run_dir.name}"), 16) % 1_000_000
    incumbent = Path(args.incumbent).read_text() if args.incumbent else None
    built = build(problem, ctx, out_dir=ctx.run_dir / "cases", seed=seed, incumbent=incumbent)
    datasets = {"train": built["train"] + built["holdout"] + built["adversarial"]["train"]
                + built["adversarial"].get("twins", [])}
    report = coverage.report(problem, ctx, datasets, features=[f for f in built["spec"].features if f["source"] == "statement"],
                             detector=built["spec"].detector or None, records=built["records"])
    ctx.log(f"A6 datasets: {report['summary']}")


if __name__ == "__main__":
    main()
