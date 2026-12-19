"""A1 - literature reviewer and formulation author (architecture sections 1, 3). Owner: A1A2 agent.

Interprets the problem, compares published approaches (slug hints the source paper, e.g. smith1999 ->
"Smith 1999"; follow the challenge definition when the paper differs and record the difference), answers
the four questions per method, and writes the initial mathematical model with an identifier for every
hard requirement. Consults research memory at the start of a new problem. Owns the original formulation.

Model calls (all charged to role "a1"):
  a1:plan       only when literature search or memory is in use: problem class, paper guess, queries
  a1:formulate  the formulation JSON (a1_prompts.FORMAT); an unusable reply is sent back with the error
  a1:revise     the revised formulation JSON plus "responses" (one per finding)
Each JSON reply gets at most FORMAT_RETRIES further attempts.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from fora import literature
from fora.agents import a1_prompts as prompts
from fora.agents.a1_text import json_block, public_stats
from fora.types import Context, Formulation, Method, Problem, Requirement, Review

FORMAT_RETRIES = 2  # further attempts after an unusable JSON reply
MAX_QUERIES = 6
REQUIREMENT_KINDS = ("constraint", "domain", "objective", "output")
MODEL_KINDS = ("exact", "relaxation", "restriction")
METHOD_ANSWERS = ("plan", "applies", "resources", "reproducible", "experiment")


class FormulationError(ValueError):
    """The model gave no usable formulation within the retries."""


# ------------------------------------------------------------------------------------------- helpers


def paper_hint(slug: str) -> str | None:
    """'smith1999' -> 'Smith 1999', 'lee2019_abc' -> 'Lee 2019'; None when the id has no name+year."""
    match = re.match(r"([a-z]+?)[_-]?((?:19|20)\d\d)(?![0-9])", slug.lower())
    return f"{match.group(1).capitalize()} {match.group(2)}" if match else None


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


def _methods(data: dict) -> list[Method]:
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
                          uses_mip=uses_mip, rank=rank, **answers))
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


def parse_formulation(data: dict, *, version: int, author: str = "A1",
                      previous: Formulation | None = None) -> Formulation:
    """Validate a formulation JSON object (prompts.FORMAT) strictly; ValueError names the first defect."""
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
    return Formulation(
        version=version, author=author, problem_class=_text(data, "problem_class"),
        sets=_text(data, "sets"), parameters=_text(data, "parameters"), variables=_variables(data),
        objective=_text(data, "objective"), constraints=_constraints(data, requirements),
        output_reconstruction=_text(data, "output_reconstruction"), requirements=requirements,
        model_kind=model_kind, methods=_methods(data), cut_families=_strings(data, "cut_families"),
        variant_differences=_strings(data, "variant_differences"), literature=cited,
        notes=_text(data, "notes", required=False),
    )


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


def _queries(problem: Problem, plan: dict, hint: str | None) -> list[str]:
    queries = []
    if hint:
        queries.append(f"{hint} {problem.name}")
    queries += plan.get("queries") or []
    if plan.get("problem_class"):
        queries.append(plan["problem_class"])
    queries.append(problem.name)
    unique = []
    for q in queries:
        if q.lower() not in {u.lower() for u in unique}:
            unique.append(q)
    return unique[:MAX_QUERIES]


def _search(queries: list[str], ctx: Context) -> list[dict]:
    try:
        return list(literature.search(queries, log=ctx.log))
    except Exception as error:  # the search is optional: a failing service never fails A1
        ctx.log(f"a1: literature search failed ({type(error).__name__}: {str(error)[:160]})")
        return []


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
        if extra is not None:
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


def formulate(problem: Problem, ctx: Context) -> Formulation:
    """Literature search (fora.literature, if ctx.settings.run["literature"]) + model knowledge +
    ctx.memory.digest(...) -> Formulation v1 (author "A1"): requirements R1.., sets, parameters, variables
    with domains, objective, constraints tagged with requirement ids, output reconstruction, model_kind,
    a ranked method portfolio (a fast constructive method, a mathematical-programming baseline and a
    specialized improvement method when the problem supports them; rank 1 = can give A2 a feasible
    solution early), known valid inequality families, variant differences, literature list.
    Saves a1/formulation-v1.json and a1/literature.json; stores literature/mathematics records in memory."""
    hint = paper_hint(problem.slug)
    search = bool(ctx.settings.run.get("literature", False))
    plan = _plan(problem, hint, ctx) if (search or ctx.memory is not None) else {}
    queries = _queries(problem, plan, hint) if search else []
    results = _search(queries, ctx) if queries else []
    digest = ""
    if results:
        try:
            digest = literature.digest(results)
        except Exception as error:
            ctx.log(f"a1: literature digest failed ({type(error).__name__})")
    recalled = _recall(problem, plan, ctx)

    messages = prompts.formulation_messages(problem, public_stats(problem), hint, plan, digest, recalled)
    formulation = _ask_json(ctx, "a1:formulate", messages,
                            lambda data: parse_formulation(data, version=1, author="A1"))
    if not formulation.literature and results:
        formulation.literature = [{"title": r.get("title", ""), "year": r.get("year"), "url": r.get("url", ""),
                                   "relevance": "search result (not assessed)"} for r in results[:5]]
    ctx.save("a1/literature.json", {"paper_hint": hint, "plan": plan, "queries": queries, "results": results,
                                    "cited": formulation.literature, "memory": recalled})
    ctx.save("a1/formulation-v1.json", formulation.to_dict())
    _remember(problem, formulation, ctx, {"hint": hint, "queries": queries})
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

    def parse(data: dict) -> Formulation:
        revised = parse_formulation(data, version=version, author="A1", previous=formulation)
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

    messages = prompts.revision_messages(problem, formulation, review, findings, feedback)
    revised = _ask_json(ctx, "a1:revise", messages, parse)
    ctx.save(f"a1/formulation-v{version}.json", revised.to_dict())
    _remember(problem, revised, ctx)
    ctx.log(f"A1: formulation v{version} after {review.checkpoint} {review.decision} ({len(findings)} findings)")
    return revised


def next_method(formulation: Formulation, tried: list[str]):
    """The best-ranked Method not in `tried` (names), or None. Used by the stopping rules."""
    done = set(tried)
    return next((m for m in sorted(formulation.methods, key=lambda m: m.rank) if m.name not in done), None)
