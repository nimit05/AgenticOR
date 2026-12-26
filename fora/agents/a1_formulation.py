"""A1 - literature reviewer and formulation author (architecture sections 1, 3). Owner: A1A2 agent.

Interprets the problem, compares published approaches (slug hints the source paper, e.g. smith1999 ->
"Smith 1999"; follow the challenge definition when the paper differs and record the difference), answers
the four questions per method, and writes the initial mathematical model with an identifier for every
hard requirement. Consults research memory at the start of a new problem. Owns the original formulation.

Literature: with [run] literature on, formulate() first runs the literature stage
(fora/agents/a1_literature.py, role "literature") and writes from its dossier; every method then lists the
dossier ids it follows (Method.sources, checked against the dossier) and its "resources" answer says why it
fits the 60 s, 2-core, pure-Python setting. Without a dossier A1 works from its own knowledge.

Model calls (charged to role "a1"):
  a1:plan       only without a dossier and with memory in use: the problem class for the memory lookup
  a1:formulate  the formulation JSON (a1_prompts.FORMAT); an unusable reply is sent back with the error
  a1:revise     the revised formulation JSON plus "responses" (one per finding)
Each JSON reply gets at most FORMAT_RETRIES further attempts.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from fora import dossier as dossiers
from fora import combined, experience, lessons
from fora import strategy as strategies
from fora.agents import a1_literature as literature_stage
from fora.agents import a1_prompts as prompts
from fora.agents.a1_literature import paper_hint
from fora.agents.a1_text import json_block, public_stats
from fora.types import BudgetExceeded, Context, Formulation, Method, Problem, Requirement, Review

FORMAT_RETRIES = 2  # further attempts after an unusable JSON reply
REQUIREMENT_KINDS = ("constraint", "domain", "objective", "output")
MODEL_KINDS = ("exact", "relaxation", "restriction")
METHOD_ANSWERS = ("plan", "applies", "resources", "reproducible", "experiment")  # plus "feasibility", "anytime"


class FormulationError(ValueError):
    """The model gave no usable formulation within the retries."""


# ------------------------------------------------------------------------------------------- helpers


def _ask_json(ctx: Context, role: str, messages: list[dict], parse: Callable[[dict], Any]) -> Any:
    """Ask, parse and validate; on failure send the error back (bounded). Keeps only the last failed reply
    in the conversation so the prompt does not grow."""
    base = list(messages)
    errors = []
    for _attempt in range(1 + FORMAT_RETRIES):
        reply = ctx.ask(role, messages)
        try:
            return parse(json_block(reply))
        except ValueError as error:
            errors.append(str(error))
            ctx.log(f"{role}: unusable reply ({str(error)[:200]})")
            messages = base + [{"role": "assistant", "content": reply}, prompts.retry_message(str(error))]
    raise FormulationError(f"{role}: no usable reply after {1 + FORMAT_RETRIES} attempts; last error: {errors[-1]}")


# ---------------------------------------------------------------------------------------- validation


def _text(data: dict, key: str, where: str = "", required: bool = True) -> str:
    value = data.get(key)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        value = "\n".join(value)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f'{where}"{key}" must be a non-empty string')
    return value.strip()


def _strings(data: dict, key: str) -> list[str]:
    value = data.get(key, [])
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f'"{key}" must be a list of strings')
    return [v.strip() for v in value if v.strip()]


def _requirements(data: dict, previous: Formulation | None) -> list[Requirement]:
    rows = data.get("requirements")
    if not isinstance(rows, list) or not rows:
        raise ValueError('"requirements" must be a non-empty list')
    out, seen = [], set()
    for k, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"requirement {k} must be an object")
        rid = str(row.get("id", "")).strip()
        if not re.fullmatch(r"R[1-9]\d*", rid):
            raise ValueError(f'requirement {k}: id "{rid}" must look like R1, R2, ...')
        if rid in seen:
            raise ValueError(f"requirement id {rid} is used twice")
        seen.add(rid)
        kind = str(row.get("kind", "")).strip().lower()
        if kind not in REQUIREMENT_KINDS:
            raise ValueError(f'{rid}: kind "{kind}" must be one of {", ".join(REQUIREMENT_KINDS)}')
        out.append(Requirement(id=rid, text=_text(row, "text", f"{rid}: "), kind=kind))
    if previous is not None:
        missing = [r.id for r in previous.requirements if r.id not in seen]
        if missing:
            raise ValueError(f"requirement ids must stay stable; missing {missing} (correct their text in place)")
        top = max((int(r.id[1:]) for r in previous.requirements if r.id[1:].isdigit()), default=0)
        old = {r.id for r in previous.requirements}
        reused = [r.id for r in out if r.id not in old and int(r.id[1:]) <= top]
        if reused:
            raise ValueError(f"new requirements must get ids after R{top}; got {reused}")
    kinds = {r.kind for r in out}
    for needed in ("objective", "output"):
        if needed not in kinds:
            raise ValueError(f'no requirement of kind "{needed}": state the {needed} rules as requirements')
    return out


def _variables(data: dict) -> str:
    rows = data.get("variables")
    if isinstance(rows, str) and rows.strip():
        raise ValueError('"variables" must be a list of {"name", "domain", "meaning"} objects')
    if not isinstance(rows, list) or not rows:
        raise ValueError('"variables" must be a non-empty list of {"name", "domain", "meaning"} objects')
    lines = []
    for k, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"variable {k} must be an object")
        name = _text(row, "name", f"variable {k}: ")
        lines.append(f"- {name} in {_text(row, 'domain', f'variable {name}: ')}: "
                     f"{_text(row, 'meaning', f'variable {name}: ')}")
    return "\n".join(lines)


def _constraints(data: dict, requirements: list[Requirement]) -> str:
    rows = data.get("constraints")
    if not isinstance(rows, list) or not rows:
        raise ValueError('"constraints" must be a non-empty list of {"id", "name", "expression", "enforces"} objects')
    ids = {r.id for r in requirements}
    covered, seen, lines = set(), set(), []
    for k, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"constraint {k} must be an object")
        cid = str(row.get("id", "")).strip()
        if not re.fullmatch(r"C[1-9]\d*", cid) or cid in seen:
            raise ValueError(f'constraint {k}: id "{cid}" must be a unique id like C1, C2, ...')
        seen.add(cid)
        enforces = row.get("enforces")
        if isinstance(enforces, str):
            enforces = [enforces]
        if not isinstance(enforces, list) or not enforces or not all(isinstance(e, str) for e in enforces):
            raise ValueError(f'{cid}: "enforces" must be a non-empty list of requirement ids')
        enforces = [e.strip() for e in enforces]
        unknown = [e for e in enforces if e not in ids]
        if unknown:
            raise ValueError(f"{cid} enforces unknown requirement ids {unknown}")
        covered.update(enforces)
        lines.append(f"{cid} [{', '.join(enforces)}] {_text(row, 'name', f'{cid}: ')}: "
                     f"{_text(row, 'expression', f'{cid}: ')}")
    uncovered = [r.id for r in requirements if r.kind == "constraint" and r.id not in covered]
    if uncovered:
        raise ValueError(f"constraint requirements {uncovered} are enforced by no constraint; tag the "
                         "constraints that enforce them or add the missing constraints")
    return "\n".join(lines)


def _sources(row: dict, name: str, known: list[str] | None) -> list[str]:
    value = row.get("sources", [])
    if value is None:
        value = []
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f'method "{name}": "sources" must be a list of dossier ids like "L1"')
    ids = list(dict.fromkeys(v.strip().upper() for v in value if v.strip()))
    if known is not None:
        unknown = [v for v in ids if v not in known]
        if unknown:
            raise ValueError(f'method "{name}" cites unknown dossier ids {unknown}; cite ids from the literature '
                             f'dossier ({", ".join(known[:12])}{", ..." if len(known) > 12 else ""}) or use [] for '
                             "the team's own design")
    return ids


def _feasibility(row: dict, name: str, constraint_ids: list[str], previous: dict[str, str] | None) -> str:
    """The method's feasibility-first strategy (CONTRACTS.md): required, and it must name at least one
    constraint requirement id (when the formulation has any). A revision that leaves it out keeps the earlier
    strategy of a method of the same name."""
    text = row.get("feasibility")
    if isinstance(text, list) and all(isinstance(v, str) for v in text):
        text = "\n".join(text)
    if (text is None or (isinstance(text, str) and not text.strip())) and previous and previous.get(name):
        return previous[name]
    if not isinstance(text, str) or len(text.strip()) < 20:
        raise ValueError(f'method "{name}": "feasibility" must state how the method first reaches a feasible '
                         "solution that honours every hard constraint family (cite their requirement ids), the "
                         "time it reserves for it and what it does when the construction fails")
    if constraint_ids and not any(re.search(rf"\b{re.escape(rid)}\b", text) for rid in constraint_ids):
        raise ValueError(f'method "{name}": "feasibility" names no constraint requirement id; say which of '
                         f'{", ".join(constraint_ids[:12])} its first construction honours (all of them, including '
                         "optional families)")
    return text.strip()


def _anytime(row: dict, name: str, previous: dict[str, str] | None) -> str:
    """The method's time budget and anytime behaviour (CONTRACTS.md, generated-solver contract points 3 and 3a):
    required. A revision that leaves it out keeps the earlier text of a method of the same name."""
    text = row.get("anytime")
    if isinstance(text, list) and all(isinstance(v, str) for v in text):
        text = "\n".join(text)
    if (text is None or (isinstance(text, str) and not text.strip())) and previous and previous.get(name):
        return previous[name]
    if not isinstance(text, str) or len(text.strip()) < 20:
        raise ValueError(f'method "{name}": "anytime" must state how the method answers ANY instance size before the '
                         "internal deadline (measured from process start, a few seconds under the limit): its first "
                         "feasible answer, how long that takes as the instance grows, and how improvement stops at the "
                         "deadline with the best feasible solution kept")
    return text.strip()


def _methods(data: dict, known: list[str] | None = None, require: bool = False,
             constraint_ids: list[str] | None = None, previous: dict[str, str] | None = None,
             previous_anytime: dict[str, str] | None = None) -> list[Method]:
    """`known`: the dossier ids sources may cite (None: no dossier, ids are not checked); `require`: at
    least one method must cite the dossier; `constraint_ids`: requirement ids of kind constraint (the
    feasibility strategy must name one); `previous`: method name -> feasibility of the formulation revised."""
    constraint_ids = list(constraint_ids or [])
    rows = data.get("methods")
    if not isinstance(rows, list) or not rows:
        raise ValueError('"methods" must be a non-empty list')
    out, names, ranks = [], set(), set()
    for k, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"method {k} must be an object")
        name = _text(row, "name", f"method {k}: ")
        if name in names:
            raise ValueError(f'method name "{name}" is used twice')
        names.add(name)
        rank = row.get("rank")
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 1 or rank in ranks:
            raise ValueError(f'method "{name}": "rank" must be a unique integer >= 1')
        ranks.add(rank)
        uses_mip = row.get("uses_mip", False)
        if not isinstance(uses_mip, bool):
            raise ValueError(f'method "{name}": "uses_mip" must be true or false')
        answers = {key: _text(row, key, f'method "{name}": ') for key in METHOD_ANSWERS}
        out.append(Method(name=name, family=_text(row, "family", f'method "{name}": ').lower(),
                          uses_mip=uses_mip, rank=rank, sources=_sources(row, name, known),
                          feasibility=_feasibility(row, name, constraint_ids, previous),
                          anytime=_anytime(row, name, previous_anytime), **answers))
    if require and known and not any(m.sources for m in out):
        raise ValueError('no method cites the literature dossier: list in each method\'s "sources" the dossier '
                         "ids (L1, L2, ...) it follows")
    out.sort(key=lambda m: m.rank)
    if out[0].rank != 1:
        raise ValueError("no method has rank 1 (the method A2 builds first)")
    for position, method in enumerate(out, 1):  # contiguous ranks
        method.rank = position
    return out


def _literature(data: dict) -> list[dict]:
    rows = data.get("literature", [])
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise ValueError('"literature" must be a list of {"title", "year", "url", "relevance"} objects')
    out = []
    for k, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not str(row.get("title", "")).strip():
            raise ValueError(f"literature entry {k} must be an object with a title")
        year = row.get("year")
        try:
            year = int(year) if year not in (None, "") else None
        except (TypeError, ValueError):
            year = None
        out.append({"title": str(row["title"]).strip(), "year": year, "url": str(row.get("url") or "").strip(),
                    "relevance": str(row.get("relevance") or "").strip()})
    return out


def _plans(data: dict, methods: list[Method], requirements: list[Requirement], values: dict,
           previous: Formulation | None) -> None:
    """Plan task 10: each method's optional "strategy" plan (fora.strategy.parse_plan), set on `methods` in place. A
    revision that leaves a method's "strategy" out keeps the earlier plan of the method of the same name, checked again
    against the revised requirements. The rank-1 method (built first, and the parent A3 searches) must have one."""
    kinds = {r.id: r.kind for r in requirements}
    rows = {str(r.get("name", "")).strip(): r for r in data.get("methods") or [] if isinstance(r, dict)}
    before = {m.name: m.strategy for m in previous.methods} if previous is not None else {}
    families = strategies.allowed(values)
    for method in methods:
        given = rows.get(method.name, {}).get("strategy")
        if given in (None, {}, ""):
            if not strategies.valid(before.get(method.name)):
                continue
            try:
                method.strategy = strategies.parse_plan(before[method.name], method=method.name, requirements=kinds,
                                                        allowed_families=families)
            except ValueError as error:
                raise ValueError(f"the earlier strategy plan of method \"{method.name}\" no longer fits the revised "
                                 f"formulation ({error}); give it a corrected \"strategy\"") from None
            continue
        method.strategy = strategies.parse_plan(given, method=method.name, requirements=kinds, allowed_families=families)
    if methods and not methods[0].strategy:
        raise ValueError(f'the rank-1 method "{methods[0].name}" has no "strategy" plan; give it one (STRATEGY PLAN)')


def parse_formulation(data: dict, *, version: int, author: str = "A1",
                      previous: Formulation | None = None, sources: list[str] | None = None,
                      require_sources: bool = False, strategy: dict | None = None) -> Formulation:
    """Validate a formulation JSON object (prompts.FORMAT) strictly; ValueError names the first defect.
    `sources`: dossier ids that methods may cite (None: not checked); `require_sources`: at least one method
    must cite one. `strategy` (plan task 10): the effective [strategy] settings when plans are on; then each method's
    "strategy" plan is validated (_plans). None (every switch off): a "strategy" key in the reply is ignored."""
    if not isinstance(data, dict):
        raise ValueError("the reply must be one JSON object")
    requirements = _requirements(data, previous)
    model_kind = str(data.get("model_kind", "")).strip().lower()
    if model_kind not in MODEL_KINDS:
        raise ValueError(f'"model_kind" must be one of {", ".join(MODEL_KINDS)}')
    if previous is not None and "literature" not in data:
        cited = list(previous.literature)
    else:
        cited = _literature(data)
    methods = _methods(data, sources, require_sources, [r.id for r in requirements if r.kind == "constraint"],
                       {m.name: m.feasibility for m in previous.methods} if previous is not None else None,
                       {m.name: m.anytime for m in previous.methods} if previous is not None else None)
    if strategy is not None:
        _plans(data, methods, requirements, strategy, previous)
    return Formulation(
        version=version, author=author, problem_class=_text(data, "problem_class"),
        sets=_text(data, "sets"), parameters=_text(data, "parameters"), variables=_variables(data),
        objective=_text(data, "objective"), constraints=_constraints(data, requirements),
        output_reconstruction=_text(data, "output_reconstruction"), requirements=requirements,
        model_kind=model_kind, methods=methods,
        cut_families=_strings(data, "cut_families"),
        variant_differences=_strings(data, "variant_differences"), literature=cited,
        notes=_text(data, "notes", required=False),
    )


def strategy_settings(ctx: Context) -> dict | None:
    """The effective [strategy] settings when plans are on (plan task 10), else None (the control)."""
    return strategies.settings(ctx.settings) if strategies.enabled(ctx.settings) else None


# --------------------------------------------------------------------------------- research inputs


def _plan(problem: Problem, hint: str | None, ctx: Context) -> dict:
    """One planning call; any failure falls back to generic queries (no retry: the plan is optional)."""
    try:
        data = json_block(ctx.ask("a1:plan", prompts.plan_messages(problem, hint)))
    except ValueError as error:
        ctx.log(f"a1:plan unusable ({str(error)[:120]}); using default queries")
        return {}
    queries = data.get("queries") if isinstance(data.get("queries"), list) else []
    return {"problem_class": str(data.get("problem_class") or "").strip(),
            "paper": str(data.get("paper") or "").strip(),
            "queries": [q.strip() for q in queries if isinstance(q, str) and q.strip()]}


def _dossier(problem: Problem, ctx: Context) -> dict | None:
    """The literature stage's dossier (built, resumed or reused); None when it is off or fails."""
    if not ctx.settings.run.get("literature", False):
        return None
    try:
        return literature_stage.review(problem, ctx)
    except BudgetExceeded:  # the review returns None for its own call budget; this is the wall clock
        raise
    except Exception as error:  # noqa: BLE001 - the dossier is an aid
        ctx.log(f"a1: literature stage failed ({type(error).__name__}: {str(error)[:160]})")
        return None


def _traceability(formulation: Formulation, dossier: dict | None) -> dict:
    """Method -> the dossier entries it cites (id, title, DOI, verification status)."""
    return {m.name: dossiers.cited(dossier, m.sources) for m in formulation.methods}


def _recall(problem: Problem, plan: dict, ctx: Context) -> str:
    if ctx.memory is None:
        return ""
    text = " ".join(x for x in (problem.name, plan.get("problem_class", ""), problem.statement[:600]) if x)
    try:
        return ctx.memory.digest(text, exclude_problem=problem.slug) or ""
    except Exception as error:
        ctx.log(f"a1: memory digest failed ({type(error).__name__}: {str(error)[:160]})")
        return ""


def _remember(problem: Problem, formulation: Formulation, ctx: Context, extra: dict | None = None) -> None:
    """Literature and (unreviewed) mathematics records for later problems. Never fails A1."""
    if ctx.memory is None:
        return
    summary = f"{problem.name}: {formulation.problem_class}"
    try:
        if extra is not None and not extra.get("dossier"):  # with a dossier the literature stage wrote it
            ctx.memory.add("literature", {
                "summary": summary, "problem_class": formulation.problem_class,
                "paper_hint": extra.get("hint"), "queries": extra.get("queries", []),
                "sources": formulation.literature, "variant_assumptions": formulation.variant_differences,
                "evidence": "sources cited by A1 from titles, abstracts and model knowledge; not read in full",
            }, problem=problem.slug)
        ctx.memory.add("mathematics", {
            "summary": summary, "problem_class": formulation.problem_class, "version": formulation.version,
            "model_kind": formulation.model_kind, "formulation": formulation.text(),
            "cut_families": formulation.cut_families, "methods": [m.name for m in formulation.methods],
            "status": "unreviewed", "conjecture": True,
        }, problem=problem.slug)
    except Exception as error:
        ctx.log(f"a1: memory update failed ({type(error).__name__}: {str(error)[:160]})")


# --------------------------------------------------------------------------------------- entry points


def _history(ctx: Context, *, include_legacy: bool = True) -> str:
    current = lessons.patterns(ctx.run_dir) if combined.discovery(ctx.settings) else (
        lessons.section(ctx.run_dir, "a1") if include_legacy else "")
    return "\n\n".join(filter(None, (experience.brief(getattr(ctx, "experience", None)), current)))


def formulate(problem: Problem, ctx: Context) -> Formulation:
    """Literature dossier (the literature stage, if ctx.settings.run["literature"]) + model knowledge +
    ctx.memory.digest(...) -> Formulation v1 (author "A1"): requirements R1.., sets, parameters, variables
    with domains, objective, constraints tagged with requirement ids, output reconstruction, model_kind,
    a ranked method portfolio (a fast constructive method, a mathematical-programming baseline and a
    specialized improvement method when the problem supports them; rank 1 = can give A2 a feasible
    solution early; each citing the dossier ids it follows), known valid inequality families, variant
    differences, literature list (the dossier entries the methods cite, with their verification status).
    Saves a1/formulation-v1.json and a1/literature.json (a combined run's proposals: a1/<side>/); stores
    literature/mathematics records in memory."""
    hint = paper_hint(problem.slug)
    dossier = _dossier(problem, ctx)
    known = dossiers.ids(dossier) if dossier else None
    plan = {"problem_class": dossier.get("problem_class", "")} if dossier else (
        _plan(problem, hint, ctx) if ctx.memory is not None else {})
    if dossier and (dossier.get("source") or {}).get("status") == "found":
        plan["paper"] = (f"{dossier['source'].get('title')} ({dossier['source'].get('year')}), "
                         f"doi:{dossier['source'].get('doi')} - verified, {dossier['source'].get('id')}")
    recalled = _recall(problem, plan, ctx)

    lit_text = dossiers.for_a1(dossier) if dossier else ""
    values = strategy_settings(ctx)  # plan task 10: None (every [strategy] switch off) leaves the prompt unchanged
    messages = prompts.formulation_messages(
        problem, public_stats(problem), hint, plan, "", recalled, dossier=lit_text,
        strategy=strategies.a1_section(values, strategies.time_text(problem, ctx.settings)) if values else "",
        history=_history(ctx, include_legacy=bool(values)))
    formulation = _ask_json(ctx, "a1:formulate", messages,
                            lambda data: parse_formulation(data, version=1, author="A1", sources=known,
                                                           require_sources=bool(known), strategy=values))
    if dossier:
        cited_ids = [(dossier.get("source") or {}).get("id")] + [s for m in formulation.methods for s in m.sources]
        formulation.literature = dossiers.cited(dossier, list(dict.fromkeys(i for i in cited_ids if i)))
    side = getattr(ctx, "side", "")  # a combined run's job (fora.tasks.JobContext): two write at once in one run folder
    folder = f"a1/{side}" if side else "a1"
    ctx.save(f"{folder}/literature.json", {"paper_hint": hint, "plan": plan,
                                           "dossier": dossiers.summary(dossier) if dossier else None,
                                           "dossier_path": str(dossiers.path(ctx.run_dir)) if dossier else None,
                                           "methods": _traceability(formulation, dossier),
                                           "cited": formulation.literature, "memory": recalled})
    ctx.save(f"{folder}/formulation-v1.json", formulation.to_dict())
    _remember(problem, formulation, ctx, {"hint": hint, "queries": [], "dossier": bool(dossier)})
    ctx.log(f"A1: formulation v1 ({formulation.model_kind}, {len(formulation.requirements)} requirements, "
            f"methods {[m.name for m in formulation.methods]})")
    return formulation


def revise(problem: Problem, formulation: Formulation, review: Review, ctx: Context) -> Formulation:
    """Answer A5's findings owned by A1: correct the model (or show exactly which equation enforces the
    requirement). Returns version + 1, keeps requirement ids stable. Saves a1/formulation-v<n>.json."""
    owners = {"A1", formulation.author}
    findings = [f for f in review.findings if f.owner in owners]
    feedback = "\n".join(review.feedback[o] for o in sorted(owners) if review.feedback.get(o))
    version = formulation.version + 1
    labels = [f"F{k}" for k in range(1, len(findings) + 1)]

    dossier = dossiers.load(ctx.run_dir)
    known = dossiers.ids(dossier) if dossier else None
    values = strategy_settings(ctx)  # plan task 10: None (every [strategy] switch off) leaves the prompt unchanged

    def parse(data: dict) -> Formulation:
        revised = parse_formulation(data, version=version, author="A1", previous=formulation, sources=known,
                                    strategy=values)
        before = {m.name: m.sources for m in formulation.methods}
        given = {str(r.get("name", "")).strip() for r in data.get("methods") or []
                 if isinstance(r, dict) and "sources" in r}
        for method in revised.methods:  # a revision that leaves "sources" out keeps the earlier citations
            if method.name not in given and before.get(method.name):
                method.sources = list(before[method.name])
        responses = data.get("responses", [])
        if not isinstance(responses, list) or not all(isinstance(r, dict) for r in responses):
            raise ValueError('"responses" must be a list of {"finding", "action", "detail"} objects')
        answered = {str(r.get("finding", "")).strip() for r in responses}
        missing = [label for label in labels if label not in answered]
        if missing:
            raise ValueError(f"no response for findings {missing}")
        lines = [f"- {str(r.get('finding', '')).strip()} ({str(r.get('action', '')).strip()}): "
                 f"{str(r.get('detail', '')).strip()}" for r in responses]
        if lines:
            revised.notes = (revised.notes + "\n\n" if revised.notes else "") + \
                f"Responses to review {review.checkpoint} (v{formulation.version} -> v{version}):\n" + "\n".join(lines)
        return revised

    fresh = combined.discovery(ctx.settings)
    research = dossiers.for_a1(dossier) if fresh and dossier else dossiers.implementation_text(dossier)
    if research:
        feedback += "\n\n" + research + "\nKeep or reject each applicable mechanism with reasons in reproducible."
    messages = prompts.revision_messages(problem, formulation, review, findings, feedback,
                                         history=_history(ctx),
                                         strategy=strategies.a1_section(values, strategies.time_text(problem, ctx.settings))
                                         if values else "")
    revised = _ask_json(ctx, "a1:revise", messages, parse)
    ctx.save(f"a1/formulation-v{version}.json", revised.to_dict())
    _remember(problem, revised, ctx)
    ctx.log(f"A1: formulation v{version} after {review.checkpoint} {review.decision} ({len(findings)} findings)")
    return revised


def next_method(formulation: Formulation, tried: list[str]):
    """The best-ranked Method not in `tried` (names), or None. Used by the stopping rules."""
    done = set(tried)
    return next((m for m in sorted(formulation.methods, key=lambda m: m.rank) if m.name not in done), None)
