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
import tempfile
import time
from pathlib import Path

from fora import coverage, engine, feasibility, instances, llm, recompute, safety
from fora.types import (CRASH, INFEASIBLE, INVALID_JSON, MEMORY, NO_OUTPUT, OK, TIMEOUT, TOO_LARGE, TRAIN,
                        BudgetExceeded, Case, Context, Problem, digest, score)

ROLE = "a6"
KINDS = ("constraint_family", "optional_field", "structural_variation", "value_range", "edge_case")
# seed blocks, disjoint from A5's (fora/agents/a5_checker.py SEED_BLOCKS: 50M-120M)
SEEDS = {"train": 10_000_000, "holdout": 20_000_000, "probe": 30_000_000, "twin": 40_000_000, "scale": 130_000_000}
# The scale ladder (P1-b): size levels of the medium and large tiers (SIZE_MAX ** level x the largest public instance;
# level 1 = the largest realistic instance the generator declares from the statement), and the other axes of every
# scale case (feature-rich, tight, moderately hard: representative, not adversarial).
SCALE_TIERS = (("medium", 0.5), ("large", 1.0))
SCALE_SHAPE = {"density": 0.6, "tightness": 0.85, "hardness": 0.6, "features": "all"}
SCALE_MIN_MULTIPLE = 2.0  # a reference whose every dimension is at most this many times the public's adds no tier
NEAR_FAILURE, EXTREME = "near-failure", "extreme"  # the disclosed failures' shapes; beyond the realistic range
LEGACY_TIERS = {"regression": NEAR_FAILURE}  # records written before plan task 3
# Plan task 3 ([data] scale_<key> overrides): redraws per tier, wall clock of probes and draws, A6 revisions for missing
# tiers (a6:scale calls), the ratio within which every achieved dimension must match its target, and an optional
# extreme size level (> 1: one more tier beyond SIZE_MAX).
SCALE = {"draws": 3, "minutes": 6.0, "revise": 1, "tolerance": 1.5, "extreme": 0.0}
PROBE_FACTOR, PROBE_MAX = 2.0, 4096.0  # probe multiples 1, 2, 4, ... (bounded below by the predictions)
PROBE_BYTES, PROBE_WITNESS_SHARE, PROBE_SECONDS = 8 * 2 ** 20, 0.25, 10.0  # no probe predicted past these
GEN_PROBE_S = 30.0  # generator allowance per probe
PROBE_SEED, REVISED_SEED = 500, 50_000  # offsets inside the scale seed block
NONLINEAR, ACCELERATING = 1.25, 0.5  # growth flags: last log-log exponent above; exponents rising by more than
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

Then describe the instance's DIMENSIONS: the collections whose counts set its size, by path ("x[]" = the length of
the list x, "x[].y[]" = the common length of the list y in every element of x, "x{{}}" = the entries of an id-keyed
object). The public instances have: {dimensions}. Say which are INDEPENDENT (real instances vary them separately,
e.g. many options but few requests) and which are coupled to others, and give each a realistic [low, high] range
from the statement and the literature. Finally name the indicators of difficulty that are not counts: coupling
(constraints linking elements), density, slack, feature flags and workload (e.g. total demand, decisions in a
solution).

Reply with exactly two fenced blocks, in this order:
```json
{{"features": [{{"id": "F1", "kind": "constraint_family|optional_field|structural_variation|value_range|edge_case",
                "text": "<what an instance must contain to exercise it>", "statement": "<the statement's words>",
                "required": true}}],
 "realistic_size": "<largest sizes in the literature, in this problem's dimensions>",
 "axes": {{"size": "...", "density": "...", "tightness": "...", "hardness": "..."}},
 "dimensions": [{{"path": "<collection path>", "text": "<what it counts>", "independent": true,
                 "coupled_with": ["<path>"], "range": [1, 1000]}}],
 "indicators": {{"coupling": "...", "density": "...", "slack": "...", "features": "...", "workload": "..."}}}}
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
    # Plan task 3: the instance's dimensions by path ({"path", "text", "independent", "coupled_with", "range"}) and
    # the non-count difficulty indicators (coupling, density, slack, features, workload). Empty in older specs.
    dimensions: list[dict] = dataclasses.field(default_factory=list)
    indicators: dict = dataclasses.field(default_factory=dict)

    def feature_text(self) -> str:
        return "\n".join(f"- {f['id']} [{f.get('kind')}]: {str(f.get('text'))[:300]}" for f in self.features) \
            or "(none listed)"

    def guidance(self) -> str:
        lines = [f"- {axis}: {str(self.axes[axis])[:400]}" for axis in instances.AXES if self.axes.get(axis)]
        if self.realistic_size:
            lines.insert(0, f"- realistic sizes in the literature: {self.realistic_size[:400]}")
        for item in self.dimensions[:12]:
            coupled = f", coupled with {item['coupled_with']}" if item.get("coupled_with") else ""
            span = f", realistic range {item['range']}" if item.get("range") else ""
            lines.append(f"- dimension {item['path']}: {str(item.get('text', ''))[:160]} "
                         f"({'independent' if item.get('independent', True) else 'dependent'}{coupled}{span})")
        lines += [f"- {key}: {str(value)[:300]}" for key, value in self.indicators.items()]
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
    llm.refuse_cut(text)  # a reply cut at an output cap gives no code (ValueError: the caller asks again)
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
              + ANALYSIS_TASK.format(schema=coverage.schema_text(schema), dimensions=instances._dimension_text(problem)))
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
        spec.dimensions = _dimension_items(data.get("dimensions"))
        spec.indicators = {k: str(v)[:400] for k, v in (data.get("indicators") or {}).items()
                           if k in INDICATORS} if isinstance(data.get("indicators"), dict) else {}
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


INDICATORS = ("coupling", "density", "slack", "features", "workload")


def _dimension_items(value) -> list[dict]:
    """A6's dimension list, cleaned: [{"path", "text", "independent", "coupled_with", "range"}] (at most 16)."""
    out = []
    for item in value if isinstance(value, list) else []:
        if not isinstance(item, dict) or not str(item.get("path") or "").strip():
            continue
        span = item.get("range")
        span = [span[0], span[1]] if isinstance(span, (list, tuple)) and len(span) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in span) else None
        coupled = item.get("coupled_with")
        out.append({"path": str(item["path"]).strip()[:120], "text": str(item.get("text", ""))[:200],
                    "independent": item.get("independent", True) is not False,
                    "coupled_with": [str(c)[:120] for c in coupled][:6] if isinstance(coupled, list) else [],
                    "range": span})
    return out[:16]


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
# Plan task 3: training cases match the STRUCTURE of failures. A target names the dimensions it needs (from the
# public instances, A6's analysis and the disclosed failures); bytes are recorded as diagnostics only and never
# become a size multiplier. The saved generator is probed at bounded sizes, its growth is fitted per dimension, and
# each tier is drawn (and redrawn within a fixed budget) until its achieved dimensions match, or it is labelled
# MISSING with the reason; a missing tier gets one new draw from a revised generator (A6, role a6:scale).


def _compact_bytes(path) -> int | None:
    """Bytes of an instance as compact JSON (a DIAGNOSTIC: never turned into a size multiplier)."""
    try:
        return len(json.dumps(json.loads(Path(path).read_text()), separators=(",", ":")))
    except (OSError, ValueError):
        return None


def tier_of(record: dict | None) -> str | None:
    """The tier a scale record carries, legacy names mapped ("regression" -> "near-failure")."""
    tier = (record or {}).get("tier")
    return LEGACY_TIERS.get(tier, tier) if tier else None


def scale_settings(ctx: Context) -> dict:
    """SCALE with the [data] scale_* overrides (draws, minutes, revise, tolerance, extreme)."""
    data = ctx.settings.data or {}
    out = dict(SCALE)
    for key in SCALE:
        if f"scale_{key}" in data:
            try:
                out[key] = float(data[f"scale_{key}"])
            except (TypeError, ValueError):
                pass
    out["draws"] = max(1, int(out["draws"]))
    out["revise"] = max(0, int(out["revise"]))
    out["tolerance"] = max(1.05, float(out["tolerance"]))
    return out


def _public_shape(problem: Problem) -> dict[str, int]:
    found: dict[str, int] = {}
    for case in problem.public:
        for path, count in (instances.case_shape(case.path) or {}).items():
            found[path] = max(found.get(path, 0), count)
    return found


def _named_dimensions(spec: "Spec | None") -> set[str] | None:
    """The independent dimension paths A6's analysis named (None: it named none, every measurable path counts)."""
    named = {str(d.get("path")) for d in (spec.dimensions if spec else []) or []
             if isinstance(d, dict) and d.get("path") and d.get("independent", True) is not False}
    return named or None


def scale_ranges(problem: Problem, references: list[Case] = (), spec: "Spec | None" = None) -> dict[str, dict]:
    """Target ranges per dimension path, from the public instances ("public": the largest count), the disclosed
    failures ("failures": [smallest, largest] over the reference cases) and A6's reading of the statement and the
    literature ("stated": its [low, high] when it gave one)."""
    public = _public_shape(problem)
    out = {path: {"public": count, "failures": None, "stated": None} for path, count in public.items()}
    for case in references or []:
        for path, count in (instances.case_shape(case.path) or {}).items():
            if path in out:
                lo, hi = out[path]["failures"] or (count, count)
                out[path]["failures"] = [min(lo, count), max(hi, count)]
    for item in (spec.dimensions if spec else []) or []:
        path = str((item or {}).get("path") or "")
        span = (item or {}).get("range")
        if path in out and isinstance(span, (list, tuple)) and len(span) == 2 \
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in span):
            out[path]["stated"] = [span[0], span[1]]
    return out


def scale_targets(problem: Problem, references: list[Case] = (), *, regression_tiers: int = 2,
                  spec: "Spec | None" = None, extreme: float = 0.0) -> list[dict]:
    """The representative tiers TRAIN must reach before A2 builds (reviewer item P1-b, plan task 3), as
    [{"tier", "levels", "why"} | {"dimensions", "reference", "bytes", "bytes_ratio"}]:
      - "medium" and "large": size levels SCALE_TIERS of the training generator's own size axis (level 1 = its
        SIZE_MAX, the largest realistic instance it declares from the statement and the literature);
      - "extreme" (only with `extreme` > 1): one size level beyond SIZE_MAX, labelled apart;
      - "near-failure": the DIMENSIONS of the `references` (the registry's regression cases: instances earlier
        solvers failed), by path (instances.shape), restricted to the paths the public instances have (and to the
        independent ones A6's analysis named, when it named any); the most distant from the public instances and
        the median when they differ by more than 2x, at most `regression_tiers`; a reference no dimension of which
        exceeds SCALE_MIN_MULTIPLE x the public instances adds nothing.
    Only dimensions are read from the references, never their content, and their compact JSON bytes are recorded as
    a diagnostic only (a byte ratio is never a size multiplier: generated bytes grow nonlinearly with the dimensions).
    The cases are drawn from A6's training generator (lineage TRAIN), disjoint from A5's suites (fora.suites)."""
    targets = [{"tier": name, "levels": {"size": level, **SCALE_SHAPE},
                "why": f"size level {level:g} of the training generator (level 1 = its SIZE_MAX, the largest realistic "
                       "instance of the statement)"} for name, level in SCALE_TIERS]
    if extreme and float(extreme) > 1.0:
        targets.append({"tier": EXTREME, "levels": {"size": float(extreme), **SCALE_SHAPE},
                        "why": f"size level {float(extreme):g}, beyond the generator's SIZE_MAX (labelled extreme: "
                               "not representative of the realistic range)"})
    public = _public_shape(problem)
    largest = max((b for b in (_compact_bytes(c.path) for c in problem.public) if b), default=0)
    if not public or regression_tiers <= 0:
        return targets
    named = _named_dimensions(spec)
    sized = []
    for case in references or []:
        dims = instances.case_shape(case.path) or {}
        chosen = {p: n for p, n in dims.items() if p in public and n >= 2 and (named is None or p in named)}
        if not chosen and named is not None:  # A6 named paths the references lack: every measurable path counts
            chosen = {p: n for p, n in dims.items() if p in public and n >= 2}
        if not chosen:
            continue
        magnitude = max(n / max(1, public[p]) for p, n in chosen.items())
        if magnitude > SCALE_MIN_MULTIPLE:
            sized.append((magnitude, case.name, chosen, _compact_bytes(case.path)))
    sized.sort(key=lambda row: (row[0], row[1]))
    picks = []
    if sized:
        picks.append(sized[-1])
        median = sized[(len(sized) - 1) // 2]
        if median[0] * 2 < sized[-1][0]:
            picks.append(median)
    for magnitude, name, dims, size in picks[:regression_tiers]:
        names = [n for m, n, _, _ in sized if magnitude / 1.5 <= m <= magnitude * 1.5][:4]
        ratio = round(size / largest, 3) if size and largest else None
        text = ", ".join(f"{p} {n}" for p, n in dims.items())
        targets.append({"tier": NEAR_FAILURE, "levels": {"size": 1.0, **SCALE_SHAPE}, "dimensions": dict(dims),
                        "reference": name, "bytes": size, "bytes_ratio": ratio,
                        "why": f"the dimensions of registry regression case(s) {names or [name]} ({text}); its "
                               f"{size} bytes ({ratio} x the largest public instance) are a diagnostic only"})
    return targets


# -- growth: probes of the saved generator at bounded sizes


def _metric(row: dict, key: str):
    value = row.get("dims", {}).get(key[5:]) if key.startswith("dims:") else row.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _segments(rows: list[dict], key: str) -> list[tuple[float, float, float, float]]:
    """Consecutive (m_a, v_a, m_b, v_b) of a metric over the probes (positive readings only, by multiple)."""
    points = sorted({(r["multiple"], v) for r in rows for v in [_metric(r, key)] if v is not None})
    return [(a[0], a[1], b[0], b[1]) for a, b in zip(points, points[1:]) if b[0] > a[0]]


def _exponents(rows: list[dict], key: str) -> list[float]:
    return [round(math.log(vb / va) / math.log(mb / ma), 3) for ma, va, mb, vb in _segments(rows, key)]


def growth(rows: list[dict]) -> dict:
    """Per metric (bytes, witness_bytes, seconds, checker_seconds and every dimension, "dims:<path>") the local
    log-log exponents between successive probes, the last one, and the flags "nonlinear" (last exponent above
    NONLINEAR) and "accelerating" (exponents rising by more than ACCELERATING: a branching tree or a size knob that
    sets a depth)."""
    keys = ["bytes", "witness_bytes", "seconds", "checker_seconds"]
    keys += sorted({f"dims:{p}" for r in rows for p in (r.get("dims") or {})})
    out = {}
    for key in keys:
        found = _exponents(rows, key)
        if not found:
            continue
        out[key] = {"exponents": found, "exponent": found[-1], "nonlinear": found[-1] > NONLINEAR,
                    "accelerating": len(found) >= 2 and max(b - a for a, b in zip(found, found[1:])) > ACCELERATING}
    return out


def _at(rows: list[dict], key: str, multiple: float, *, accelerate: bool = False) -> float | None:
    """The metric predicted at `multiple`: log-log interpolation between the probes around it, else extrapolation
    with the nearest segment's exponent; with `accelerate` (cost bounds: be conservative) the last exponent above the
    probes also rises by its own last increase (accelerating growth: a branching tree, a knob that sets a depth)."""
    segments = _segments(rows, key)
    if not segments:
        points = [(r["multiple"], _metric(r, key)) for r in rows if _metric(r, key) is not None]
        return points[0][1] if points else None
    for ma, va, mb, vb in segments:
        if ma <= multiple <= mb:
            return va * (multiple / ma) ** (math.log(vb / va) / math.log(mb / ma))
    ma, va, mb, vb = segments[0] if multiple < segments[0][0] else segments[-1]
    exponent = math.log(vb / va) / math.log(mb / ma)
    if multiple > mb:
        found = _exponents(rows, key)
        if accelerate:
            exponent += max(0.0, found[-1] - found[-2]) if len(found) >= 2 else 0.0
        return vb * (multiple / mb) ** exponent
    return va * (multiple / ma) ** exponent


def _exponent_at(rows: list[dict], key: str, multiple: float) -> float | None:
    """The local log-log growth exponent of a metric at `multiple` (the probe segment around it, else the nearest)."""
    segments = _segments(rows, key)
    if not segments:
        return None
    ma, va, mb, vb = next((seg for seg in segments if seg[0] <= multiple <= seg[2]),
                          segments[0] if multiple < segments[0][0] else segments[-1])
    return math.log(vb / va) / math.log(mb / ma)


def _reach(rows: list[dict], path: str, count: float) -> float | None:
    """The size multiple at which dimension `path` reaches `count` (interpolated between the probes around it,
    extrapolated with the nearest segment beyond them); None when the size knob does not grow it."""
    key = f"dims:{path}"
    segments = [s for s in _segments(rows, key) if s[3] > s[1]]
    if not segments:
        return None
    for ma, va, mb, vb in segments:
        if va <= count <= vb:
            return ma * (count / va) ** (math.log(mb / ma) / math.log(vb / va))
    ma, va, mb, vb = segments[0] if count < segments[0][1] else segments[-1]
    return max(1.0, (ma if count < va else mb) * (count / (va if count < va else vb))
               ** (math.log(mb / ma) / math.log(vb / va)))


def plan_shape(rows: list[dict], dims: dict[str, int], tolerance: float) -> dict:
    """How the size knob alone would reach a target shape: per dimension the multiple that reaches it ("needs"),
    the compromise multiple (the geometric middle of the extremes, minimising the worst ratio), the dimensions,
    bytes and witness bytes predicted there, the worst ratio and whether it is within `tolerance` ("reachable").
    Dimensions the size knob does not grow are "fixed" (reachable only when already within tolerance)."""
    needs = {p: _reach(rows, p, n) for p, n in dims.items()}
    growing = [m for m in needs.values() if m]
    multiple = math.sqrt(min(growing) * max(growing)) if growing else 1.0
    predicted = {p: _at(rows, f"dims:{p}", multiple) for p in dims}
    ratios = {p: (v / n if v else 0.0) for (p, n), v in zip(dims.items(), predicted.values())}
    worst = max((max(r, 1 / r) if r > 0 else math.inf) for r in ratios.values()) if ratios else math.inf
    return {"multiple": round(multiple, 3), "needs": {p: (round(m, 2) if m else None) for p, m in needs.items()},
            "predicted": {p: (round(v) if v else None) for p, v in predicted.items()},
            "bytes": _round(_at(rows, "bytes", multiple)), "witness_bytes": _round(_at(rows, "witness_bytes", multiple)),
            "worst": round(worst, 2) if math.isfinite(worst) else None, "reachable": worst <= tolerance}


def _round(value):
    return round(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def shape_status(actual: dict[str, int] | None, target: dict[str, int], tolerance: float) -> tuple[str, dict]:
    """("achieved" | "extreme" | "undersized", {path: actual / target}) of a drawn case against a target shape:
    achieved when every dimension is within `tolerance` of its target, extreme when one overshoots it (kept, labelled
    apart), undersized otherwise (it cannot stand in for the tier)."""
    ratios = {p: round((actual or {}).get(p, 0) / n, 3) for p, n in target.items()}
    if all(1 / tolerance <= r <= tolerance for r in ratios.values()):
        return "achieved", ratios
    if any(r > tolerance for r in ratios.values()):
        return EXTREME, ratios
    return "undersized", ratios


def probe(problem: Problem, ctx: Context, code: str, *, wanted: dict[str, int], seed: int, deadline: float,
          folder: Path) -> list[dict]:
    """The saved generator at bounded sizes: multiples 1, PROBE_FACTOR, PROBE_FACTOR**2, ... (shape SCALE_SHAPE),
    each measured (dimensions, bytes, witness bytes, generator seconds and memory, the checker's time and memory on
    the witness, or why the draw was dropped). Stops when every `wanted` dimension is reached, when a draw is dropped
    or fails, when the time is spent, or when the next probe is PREDICTED (with an allowance for accelerating growth)
    to pass PROBE_BYTES, PROBE_WITNESS_SHARE of the answer limit or PROBE_SECONDS: probes measure growth, they are not
    cases (no TRAIN case is kept)."""
    rows: list[dict] = []
    multiple, index = 1.0, 0
    while multiple <= PROBE_MAX and time.time() < deadline:
        name = instances._knob_name("probe", index, seed + index)
        instances.generate(problem, code, ctx, kind=TRAIN, out_dir=folder, seed=seed + index, prefix="probe",
                           start=index, knobs=[{"size": 0.0, "multiple": multiple, **SCALE_SHAPE}],
                           timeout=max(10.0, min(deadline - time.time(), 2 * GEN_PROBE_S)))
        kept = instances.records(folder).get(name)
        record = kept or instances.rejections(folder).get(name) or {}
        rows.append({"multiple": multiple, "dims": record.get("dims") or {}, "bytes": record.get("bytes"),
                     "witness_bytes": record.get("witness_bytes"), "seconds": record.get("seconds"),
                     "generator_mb": record.get("generator_mb"), "checker_seconds": record.get("checker_seconds"),
                     "checker_mb": record.get("checker_mb"), "declared": record.get("declared"),
                     "witness": bool((kept or {}).get("witness")),
                     "dropped": None if kept else (record.get("reason") or "no result")})
        if not kept or not record.get("dims"):
            break
        if wanted and all(record["dims"].get(p, 0) >= n for p, n in wanted.items()):
            break
        following = multiple * PROBE_FACTOR
        budget = {"bytes": PROBE_BYTES, "witness_bytes": PROBE_WITNESS_SHARE * engine.MAX_SOLUTION_BYTES,
                  "seconds": PROBE_SECONDS}
        if any((_at(rows, key, following, accelerate=True) or 0) > cap for key, cap in budget.items()):
            break
        multiple, index = following, index + 1
    return rows


def _probe_table(rows: list[dict], paths: list[str]) -> str:
    head = "| multiple | " + " | ".join(paths) + " | bytes | witness bytes | generator s | checker s |"
    lines = [head, "|" + "---|" * (len(paths) + 5)]
    for r in rows:
        lines.append(f"| {r['multiple']:g} | " + " | ".join(str((r.get('dims') or {}).get(p, '-')) for p in paths)
                     + f" | {r.get('bytes')} | {r.get('witness_bytes')} | {r.get('seconds')} | {r.get('checker_seconds')} |")
    return "\n".join(lines)


SCALE_TASK = """# Task: reach the dimensions of real failures
Your training generator (below) was probed at increasing sizes. Its dimensions grow together with knobs["size"],
so it cannot produce the SHAPE of the instances earlier solvers failed on:

{table}

Missing tiers (target dimensions; only their sizes are known, never their content):
{missing}

Return the complete revised generator (same contract: SIZE_MAX, generate(seed, knobs) with a planted witness the
published checker accepts) that ALSO honours knobs.get("dimensions"): a dict {{"<path>": count}} naming dimensions
to set to exactly that count, independently of each other and of knobs["size"] (unnamed dimensions keep following
knobs["size"]). Paths: "x[]" is the length of the list x, "x[].y[]" the common length of the list y in every element
of x, "x{{}}" the number of entries of an id-keyed object. Declare DIMENSIONS = {{"<path>": "<what it counts>"}} for the
paths you honour. Keep every instance feasible and consistent, the witness small enough to submit (well under 16 MB:
keep quantities that inflate it, such as the number of decisions in the witness, bounded by the named dimensions
rather than by products of them), the published checker within its limits, and the generator fast and in memory
linear in the instance. Reply with one ```python block holding the complete module."""


def _revise(problem: Problem, ctx: Context, code: str, rows: list[dict], missing: list[dict], *, deadline: float) -> str:
    """One a6:scale call: the generator revised to honour knobs["dimensions"] (safety-checked). Raises Unavailable."""
    paths = sorted({p for t in missing for p in t["dimensions"]})
    text = "\n".join(f"- {t['tier']}: " + ", ".join(f"{p} = {n}" for p, n in t["dimensions"].items())
                     + f" ({t.get('missing', '')[:300]})" for t in missing)
    prompt = (f"{problem.spec_text()}\n## Your generator\n```python\n{code.rstrip()}\n```\n\n"
              + SCALE_TASK.format(table=_probe_table(rows, paths), missing=text))
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]

    def parse(reply: str) -> str:
        found = next(iter(_python_blocks(reply)), "")
        if not found:
            raise ValueError("the reply has no ```python block holding the revised generator")
        try:
            safety.check(found, entry="generate", arity=2)
        except safety.Unsafe as error:
            raise ValueError(f"the revised generator is rejected: {error}") from None
        return found

    return _ask(ctx, f"{ROLE}:scale", messages, parse, reasks=0, deadline=deadline)


def _draw(problem: Problem, ctx: Context, code: str, *, folder: Path, prefix: str, index: int, seed: int,
          levels: dict, deadline: float) -> tuple[Case | None, dict, list[str]]:
    """One scale draw: (the case or None, its record or rejection diagnostics, problems)."""
    made, problems = instances.generate(problem, code, ctx, kind=TRAIN, out_dir=folder, seed=seed, prefix=prefix,
                                        start=index, knobs=[levels],
                                        timeout=max(30.0, min(deadline - time.time() + 30.0,
                                                              20.0 + 2 * instances.GEN_TIMEOUT_S)))
    name = instances._knob_name(prefix, index, seed)
    case = next((c for c in made if c.name == name), None)
    record = (instances.records(folder).get(name) if case else instances.rejections(folder).get(name)) or {}
    return case, dict(record, name=name), problems


def _forget(case: Case, folder: Path, why: str) -> None:
    """A superseded draw leaves TRAIN: its files go, its record moves to the rejection diagnostics."""
    found = instances.records(folder)
    record = found.pop(case.name, None)
    (folder / "records.json").write_text(json.dumps(found, indent=2))
    if record is not None:
        instances._merge_records(folder / "rejected", {case.name: record | {"reason": why}})
    for path in (Path(case.path), Path((case.expected or {}).get("witness") or "")):
        if path.name and path.is_file():
            path.unlink()


def scale_cases(problem: Problem, ctx: Context, *, out_dir: Path, seed: int, targets: list[dict]) \
        -> tuple[list[Case], list[str]]:
    """The scale ladder's TRAIN cases (P1-b, plan task 3), from the saved training generator (<out_dir>/train/
    generator.py; no model call unless a tier is missing), named scale-k<i>-<seed> and written beside the train cases
    with their planted witnesses checked by the published checker (no size cap; a witness the checker cannot judge
    within its limits, or above the answer limit, is dropped with its diagnostics kept).

    Size-level tiers are drawn as asked. A target with "dimensions" is planned from bounded PROBES of the generator
    (probe(), growth(), plan_shape()): drawn at the multiple that best matches its shape (with knobs["dimensions"]
    when the generator declares those paths in DIMENSIONS), then redrawn with adjusted dimensions and new seeds within
    [data] scale_draws and scale_minutes until its achieved dimensions are within scale_tolerance (shape_status). A
    shape the size knob cannot reach is not drawn (the byte-ratio overshoot): it is labelled missing. Missing tiers
    get bounded new draws from a generator A6 revises to honour knobs["dimensions"] ([data] scale_revise calls of role
    a6:scale), written with its own generator.py under <out_dir>/scale/ (its own TRAIN lineage). A small survivor never
    satisfies a large tier; an overshooting valid case is kept labelled "extreme".

    Each kept record carries "tier", "status", "target", "why" and the generator version; <out_dir>/scale/tiers.json
    (scale_report) holds per tier the target and achieved dimensions, seed, generator version, status, rejection
    reasons, the probes and growth, and the gaps (missing tiers). Returns (cases, problems); no generator or no
    target: ([], [why])."""
    out_dir = Path(out_dir)
    train_dir, scale_dir = out_dir / "train", out_dir / "scale"
    saved = train_dir / "generator.py"
    if not targets:
        return [], ["no scale target"]
    if not saved.is_file():
        return [], ["no training generator was saved (train/generator.py): the scale ladder needs A6's generator"]
    cfg = scale_settings(ctx)
    start = time.time()
    deadline = start + 60.0 * float(cfg["minutes"])
    if math.isfinite(ctx.budget.remaining_s()):
        deadline = min(deadline, start + max(0.0, ctx.budget.remaining_s()))
    code = saved.read_text()
    first = SEEDS["scale"] + seed
    tolerance = float(cfg["tolerance"])
    wanted: dict[str, int] = {}
    for target in targets:
        for path, count in (target.get("dimensions") or {}).items():
            wanted[path] = max(wanted.get(path, 0), int(count))
    report = {"generator": digest(code), "tolerance": tolerance, "probes": [], "growth": {}, "tiers": [], "gaps": [],
              "revision": None}
    if wanted:
        with tempfile.TemporaryDirectory(prefix="fora-probe-") as scratch:
            report["probes"] = probe(problem, ctx, code, wanted=wanted, seed=first + PROBE_SEED, deadline=deadline,
                                     folder=Path(scratch))
        report["growth"] = growth(report["probes"])
    declared = set(next((r.get("declared") for r in report["probes"] if r.get("declared")), None) or [])
    cases: list[Case] = []
    problems: list[str] = []
    notes: dict[str, dict] = {}
    for index, target in enumerate(targets):
        row = _ladder_tier(problem, ctx, code, target, index=index, first=first, folder=train_dir, prefix="scale",
                           rows=report["probes"], declared=declared, cfg=cfg, deadline=deadline)
        problems += row.pop("problems", [])
        if row.get("case") is not None:
            cases.append(row["case"])
            notes[row["case"].name] = row["note"]
        cases += row.pop("extra", [])
        notes |= row.pop("extra_notes", {})
        report["tiers"].append({k: v for k, v in row.items() if k not in ("case", "note")})
    missing = [(i, t, row) for i, (t, row) in enumerate(zip(targets, report["tiers"]))
               if row["status"] != "achieved" and t.get("dimensions")]
    # Share the revision deadline across all attempts. Keep every earlier draw
    # beside the exact generator that produced it, including undersized draws.
    until = min(max(deadline, time.time() + 30.0 * float(cfg["minutes"])),
                time.time() + ctx.budget.remaining_s())
    revisions = []
    for attempt in range(1, cfg["revise"] + 1):
        if not missing or time.time() >= until:
            break
        folder = scale_dir if attempt == 1 else out_dir / f"scale-r{attempt}"
        revised = _scale_revision(problem, ctx, code, report, missing, first=first, folder=folder, cfg=cfg,
                                  deadline=until, attempt=attempt)
        problems += revised.pop("problems", [])
        cases += revised.pop("cases", [])
        revisions.append(revised)
        for (_, _, original), drawn in zip(missing, revised["tiers"]):
            if drawn["status"] != "achieved":
                original["missing"] = f"revision {attempt}: {drawn.get('missing')} (achieved {drawn.get('actual')})"
        missing = [item for item in missing if item[2]["status"] != "achieved"]
        if (folder / "generator.py").is_file() and revised["adopted"]:
            code = (folder / "generator.py").read_text()
        report["revision"] = dict(revised, calls=sum(r["calls"] for r in revisions), attempts=revisions,
                                  adopted=any(r["adopted"] for r in revisions))
    if notes:
        instances._merge_records(train_dir, {n: dict(instances.records(train_dir).get(n) or {}) | v
                                             for n, v in notes.items() if n in instances.records(train_dir)})
    report["gaps"] = [{"tier": t["tier"], "target": t.get("target"), "why": t.get("missing")}
                      for t in report["tiers"] if t["status"] != "achieved"]
    report["seconds"] = round(time.time() - start, 1)
    scale_dir.mkdir(parents=True, exist_ok=True)
    (scale_dir / "tiers.json").write_text(json.dumps(report, indent=2, default=str))
    return cases, problems


def scale_report(out_dir: Path) -> dict:
    """<out_dir>/scale/tiers.json as scale_cases() left it ({} when absent)."""
    try:
        return json.loads((Path(out_dir) / "scale" / "tiers.json").read_text())
    except (OSError, ValueError):
        return {}


def _ladder_tier(problem: Problem, ctx: Context, code: str, target: dict, *, index: int, first: int, folder: Path,
                 prefix: str, rows: list[dict], declared: set[str], cfg: dict, deadline: float) -> dict:
    """Draw one tier (with redraws). Returns its tier row ({"tier", "target", "status", "case", "note", ...})."""
    tolerance = float(cfg["tolerance"])
    dims = {p: int(n) for p, n in (target.get("dimensions") or {}).items()}
    row = {"tier": target["tier"], "target": dims or {"size": target["levels"].get("size")},
           "reference": target.get("reference"), "bytes_target": target.get("bytes"),
           "bytes_ratio": target.get("bytes_ratio"), "status": "missing", "attempts": [], "problems": []}
    levels = dict(target["levels"])
    request = dict(dims)
    if dims:
        plan = plan_shape(rows, dims, tolerance) if rows else {"reachable": False, "multiple": 1.0}
        row["plan"] = plan
        if target.get("bytes_ratio"):  # what the byte ratio would have asked: a diagnostic, never used
            ratio = float(target["bytes_ratio"])
            row["byte_ratio_prediction"] = {"multiple": ratio, "dims": {p: _round(_at(rows, f"dims:{p}", ratio))
                                                                        for p in dims},
                                            "bytes": _round(_at(rows, "bytes", ratio)),
                                            "witness_bytes": _round(_at(rows, "witness_bytes", ratio))}
        honoured = set(dims) <= declared
        levels["multiple"] = max(1.0, float(plan.get("multiple") or 1.0))
        plausible = plan.get("reachable") or (plan.get("worst") or math.inf) <= tolerance ** 2  # draw, then measure
        if not plausible and not honoured:
            coupled = ", ".join(f"{p} (x{m:g})" for p, m in (plan.get("needs") or {}).items() if m) or "none"
            row["missing"] = (f"the size knob couples the dimensions (multiples needed: {coupled}; at best x"
                              f"{plan.get('multiple', 1):g} the worst dimension is off by {plan.get('worst')}x, predicted "
                              f"{plan.get('predicted')}) and the generator declares no DIMENSIONS for "
                              f"{sorted(set(dims) - declared)}: the shape cannot be drawn by size")
            return row
        if honoured:
            levels["dimensions"] = dict(request)
    best: tuple | None = None
    attempts = int(cfg["draws"])
    for attempt in range(attempts):
        if attempt and time.time() >= deadline:
            row["attempts"].append({"attempt": attempt, "skipped": "the scale budget is spent"})
            break
        seed = first + index + 1000 * attempt
        case, record, found = _draw(problem, ctx, code, folder=folder, prefix=prefix, index=index, seed=seed,
                                    levels=levels, deadline=deadline)
        row["problems"] += found
        actual = record.get("dims") or {}
        entry = {"attempt": attempt, "seed": seed, "name": record["name"], "dims": actual,
                 "multiple": levels.get("multiple"), "request": levels.get("dimensions"), "bytes": record.get("bytes"),
                 "witness_bytes": record.get("witness_bytes"), "generator": record.get("generator"),
                 "checker_seconds": record.get("checker_seconds"), "checker_mb": record.get("checker_mb")}
        if case is None or not (case.expected or {}).get("feasible"):
            entry["rejected"] = record.get("reason") or "no witnessed case"
            row["attempts"].append(entry)
            if case is not None:
                _forget(case, folder, "no accepted witness")
            continue  # a new draw (new seed) within the budget
        status, ratios = shape_status(actual, dims, tolerance) if dims else ("achieved", {})
        entry |= {"status": status, "ratios": ratios}
        row["attempts"].append(entry)
        score = max((max(r, 1 / r) for r in ratios.values() if r > 0), default=1.0)
        if best is None or score < best[0]:
            if best is not None:
                _forget(best[1], folder, "superseded by a draw closer to the target shape")
            best = (score, case, entry)
        else:
            _forget(case, folder, "a draw farther from the target shape than the one kept")
        if status == "achieved":
            break
        if set(dims) <= declared:  # adjust each declared dimension on its own
            request = {p: max(1, int(round(request[p] * min(4.0, max(0.25, n / max(1, actual.get(p) or 1))))))
                       for p, n in dims.items()}
            levels["dimensions"] = dict(request)
        else:  # only the size knob: move it to the middle of the worst over- and undershoot, by the local growth
            logs = [math.log(n / max(1, actual.get(p) or 1))
                    / max(0.05, _exponent_at(rows, f"dims:{p}", levels["multiple"]) or 1.0) for p, n in dims.items()]
            levels["multiple"] = max(1.0, levels["multiple"] * math.exp((max(logs) + min(logs)) / 2))
    if best is None:
        reasons = sorted({str(a.get("rejected")) for a in row["attempts"] if a.get("rejected")})
        row["missing"] = "no valid draw: " + "; ".join(r[:240] for r in reasons[:3])
        return row
    _score, case, entry = best
    status = entry["status"]
    row.update(status=status, case_name=case.name, seed=entry["seed"], actual=entry["dims"], bytes=entry["bytes"],
               witness_bytes=entry["witness_bytes"], generator=entry["generator"])
    if status != "achieved":  # kept as TRAIN, labelled by what it is; the tier stays missing
        row["missing"] = (f"the closest valid draw is {status} (achieved / target {entry.get('ratios')}): it cannot "
                          f"stand in for the {target['tier']} tier")
    row["case"] = case
    row["note"] = {"tier": target["tier"], "status": status, "target": row["target"], "why": target.get("why", ""),
                   "reference": target.get("reference"), "attempt": entry["attempt"]}
    return row


def _scale_revision(problem: Problem, ctx: Context, code: str, report: dict, missing: list, *, first: int,
                    folder: Path, cfg: dict, deadline: float, attempt: int = 1) -> dict:
    """A NEW DRAW for missing tiers: one a6:scale call revises the generator to honour knobs["dimensions"], then the
    missing tiers are drawn from it into `folder` (its generator.py beside them: its own TRAIN lineage). Never
    raises: a failed revision leaves the tiers missing (recorded)."""
    out = {"calls": 0, "adopted": False, "cases": [], "problems": [], "tiers": []}
    targets = [dict(t, missing=row.get("missing", "")) for _, t, row in missing]
    try:
        out["calls"] = 1
        revised = _revise(problem, ctx, code, report["probes"], targets, deadline=deadline)
    except (Unavailable, BudgetExceeded) as error:
        out["why"] = f"revision unavailable: {str(error)[:300]}"
        return out
    except Exception as error:  # noqa: BLE001 - the tiers stay missing, the other cases stay usable
        out["why"] = f"revision failed: {type(error).__name__}: {str(error)[:300]}"
        return out
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "generator.py").write_text(revised)
    out["generator"] = digest(revised)
    notes = {}
    for index, target, row in missing:
        drawn = _ladder_tier(problem, ctx, revised, target, index=index, first=first + attempt * REVISED_SEED,
                             folder=folder, prefix=f"scale-r{attempt}", rows=[], declared=set(target.get("dimensions") or {}), cfg=cfg,
                             deadline=deadline)
        out["problems"] += drawn.pop("problems", [])
        if drawn.get("case") is not None:
            out["cases"].append(drawn["case"])
            notes[drawn["case"].name] = drawn["note"] | {"revised": True}
        tier_row = {k: v for k, v in drawn.items() if k not in ("case", "note")}
        out["tiers"].append(tier_row)
        if tier_row["status"] == "achieved":
            row.update(status="achieved", case_name=tier_row.get("case_name"), actual=tier_row.get("actual"),
                       seed=tier_row.get("seed"), generator=tier_row.get("generator"), revised=True,
                       bytes=tier_row.get("bytes"), witness_bytes=tier_row.get("witness_bytes"))
            row["missing_before"] = row.pop("missing", None)
    if notes:
        instances._merge_records(folder, {n: dict(instances.records(folder).get(n) or {}) | v
                                          for n, v in notes.items() if n in instances.records(folder)})
    out["adopted"] = bool(out["cases"])
    if not out["adopted"]:
        (folder / "generator.py").unlink(missing_ok=True)
    return out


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
              seed: int, expose=None) -> dict:
    """The adversarial loop: the fixed LADDER, then up to `rounds` A6-guided rounds, within `minutes`.
    Returns {"train": [Case], "twins": [Case], "validation": [] (A6 makes no scored case), "rows": [...],
    "generator": code, "minutes", "calls", "unsampled": [Case]}; every case is of kind TRAIN. `keep` bounds "train", a
    sample of the defeats; "unsampled" holds every other witnessed probe with a feasibility failure or no usable
    measurement (expected["class"]; None: the host slept). `expose`(cases, generator source) is called before the
    incumbent runs on a round's cases."""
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
        if made and expose is not None:
            expose(made, current)
        wall, mono = time.time(), time.monotonic()
        report = engine.evaluate(incumbent, made, slug=problem.slug, python=ctx.python,
                                 checker=recompute.checker_for(problem, ctx), workers=ctx.workers,
                                 keep=folder / "runs") if made else None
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
    sampled = {r["case"] for r in kept}
    unsampled = [dataclasses.replace(cases_by_name[r["case"]], kind=TRAIN, expected=cases_by_name[r["case"]].expected
                                     | {"class": None if r.get("suspect") else r["class"], "a6_probe": True})
                 for r in rows if r["case"] not in sampled and r["class"] not in (None, feasibility.GAP)]
    record = {"rows": rows, "kept": [r["case"] for r in kept], "train": [c.name for c in train],
              "twins": [c.name for c in twins], "notes": notes,
              "minutes": round((time.time() - start) / 60, 2), "calls": ctx.budget.used.get(ROLE, 0) - calls_before,
              "generator_revised": current != code}
    (out_dir / "adversarial.json").write_text(json.dumps(record, indent=2, default=str))
    if current != code:
        (out_dir / "generator.py").write_text(current)
    ctx.log(f"A6: adversarial loop kept {len(kept)} defeating case(s) of {len(rows)} in {record['minutes']} min")
    return {"train": train, "twins": twins, "validation": [], "rows": rows, "generator": current, "notes": notes,
            "minutes": record["minutes"], "calls": record["calls"], "unsampled": unsampled}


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
