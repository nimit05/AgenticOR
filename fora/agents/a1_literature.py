"""A1's literature stage: a cited literature dossier per problem, built before A1 formulates. Owner: A1A2.

Role "literature" (its own models and call budget, `[literature]` in fora.toml). Two model calls:
  literature:plan        problem class, the likely source paper, works the model knows (to be checked) and
                         topic queries
  literature:synthesize  from the retrieved and checked records: the source paper, variant differences, the
                         relevant works with what each contributes, methods (with why they fit 60 s, 2 vCPU,
                         pure Python), construction / neighbourhood / repair ideas, valid inequality families,
                         decompositions, preprocessing, bounds and benchmark characteristics
Retrieval between the calls (fora.literature, no key needed): identify the source paper on Crossref from the
problem id's author and year (generic: paper_hint) and the model's guess; check every work the model names
against Crossref / arXiv metadata; topic searches; works citing the source paper (OpenCitations).
Works the synthesis adds are checked too. Every entry ends up "verified" or "unverified"; every claim keeps
its sources and its basis (abstract or model knowledge), and claims without a verified source are labelled
UNVERIFIED (fora.dossier).

Development time only: nothing here reaches a generated solver except through A1-A4's own reasoning. The
benchmark's reference code and formulation files are not used.

Outputs: <run>/literature/dossier.json, dossier.md, retrieval.json, ejor.json and a copy keyed by the statement's hash in
<state>/literature/dossiers/ (academic work only). A new combined run refreshes both reviews and adds implementations.json. A "literature" record in
research memory. CLI: python -m fora.agents.a1_literature [slugs ...] (stage only, no solvers).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from fora import combined, config, dossier as dossiers, literature, research
from fora.agents import a1_implementations
from fora.agents.a1_text import clip, json_block, public_stats
from fora.types import Budget, BudgetExceeded, Context, Problem

ROLE = "literature"
VERSION = 2  # recover missing abstracts before synthesis and validate the stated evidence basis
FORMAT_RETRIES = 1
MAX_KNOWN = 14  # works the planner may name
MAX_QUERIES = 6
MAX_POOL = 40  # records shown to the synthesis
MAX_CITING = 10
MAX_EXTRA = 8  # works the synthesis may add (each checked)
EXTRA_CHECK_S = 30.0  # retrieval time always left for checking the synthesis's added works
ROLES = ("source", "exact", "heuristic", "metaheuristic", "decomposition", "inequalities", "preprocessing",
         "bounds", "benchmark", "survey", "related")

SYSTEM = """You are A1's literature reviewer in a team that builds optimization solvers for the FrontierOR \
Challenge. The team writes one standalone Python solver per problem. It runs on unseen instances offline with \
2 vCPU, 4 GB of memory, a hard limit of 10, 60 or 300 seconds per instance, pure Python plus numpy, scipy \
(HiGHS), highspy, OR-Tools CP-SAT, networkx and pulp; no commercial solver, no network. An infeasible or late \
answer scores zero.

Your job is a literature review that helps the team choose and build methods. Be accurate about sources:
- Only name works you are confident exist; give authors (family names), year, title and venue as precisely \
as you can, and a DOI only if you are sure of it. Every work is checked against bibliographic databases; \
works that cannot be found are marked unverified and their claims are treated as hypotheses.
- Say whether what you state about a work comes from its abstract (shown to you) or from your own knowledge.
- The challenge statement is the definition. Where a paper studies a different variant, say so."""


# ------------------------------------------------------------------------------------------- helpers


def paper_hint(slug: str) -> str | None:
    """'smith1999' -> 'Smith 1999', 'lee2019_abc' -> 'Lee 2019'; None when the id has no name+year."""
    match = re.match(r"([a-z]+?)[_-]?((?:19|20)\d\d)(?![0-9])", slug.lower())
    return f"{match.group(1).capitalize()} {match.group(2)}" if match else None


def spec_hash(problem: Problem) -> str:
    return hashlib.sha256(problem.spec_text().encode()).hexdigest()[:12]


def _settings(ctx: Context) -> dict:
    lit = getattr(ctx.settings, "literature", None)
    return dict(lit) if isinstance(lit, dict) else dict(config.LITERATURE)


def _state_dir(ctx: Context) -> Path:
    return Path(getattr(ctx.settings, "state_dir", ctx.run_dir / "state")) / "literature"


def _ask_json(ctx: Context, role: str, messages: list[dict], parse: Callable[[dict], Any]) -> Any:
    base = list(messages)
    error = ""
    for _attempt in range(1 + FORMAT_RETRIES):
        reply = ctx.ask(role, messages)
        try:
            return parse(json_block(reply))
        except ValueError as exc:
            error = str(exc)
            ctx.log(f"{role}: unusable reply ({error[:200]})")
            messages = base + [{"role": "assistant", "content": reply}, {"role": "user", "content": (
                f"Your reply could not be used: {error}\nReply again with the complete JSON object in one "
                "```json block.")}]
    raise ValueError(f"{role}: no usable reply; last error: {error}")


def _str(value, limit: int = 2000) -> str:
    if isinstance(value, list):
        value = "; ".join(str(v) for v in value)
    return " ".join(str(value or "").split())[:limit]


def _year(value) -> int | None:
    try:
        year = int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None
    return year if 1900 <= year <= 2100 else None


def _authors(value) -> list[str]:
    if isinstance(value, str):
        value = re.split(r";|,| and ", value)
    return [" ".join(str(a).split()) for a in value or [] if str(a).strip()][:8]


def _claim(row: dict) -> dict:
    return {"title": _str(row.get("title"), 400), "authors": _authors(row.get("authors")), "year": _year(row.get("year")),
            "venue": _str(row.get("venue"), 200), "doi": literature.normalize_doi(row.get("doi") or "")}


# -------------------------------------------------------------------------------------------- prompts


def plan_messages(problem: Problem, hint: str | None, stats: str, memory: str) -> list[dict]:
    hint_line = (f"The problem id suggests a source paper by {hint} (author family name and year, guessed from "
                 "the id; it may be wrong, and some problems have no source paper).\n" if hint else
                 "The problem id names no author and year.\n")
    user = (
        f"{problem.spec_text()}\n## Public instances (structure only)\n{stats}\n\n{hint_line}"
        + (f"\n## Research memory from earlier problems (unreviewed)\n{memory}\n" if memory else "")
        + "\n## Task\nPlan the literature review. Reply with one JSON object in a ```json block:\n"
        '{"problem_class": "short name of the problem class",\n'
        ' "source": {"title": "...", "authors": ["family names"], "year": 1999, "venue": "...", "doi": ""} '
        "or null when you do not know a source paper,\n"
        f' "known_works": [up to {MAX_KNOWN} works you are confident exist and that matter most for solving '
        "this challenge within its limits: the strongest exact methods, heuristics and metaheuristics, "
        "decompositions (column generation, Benders, Lagrangian), valid inequality families, preprocessing, "
        "bounds, surveys and benchmark sets. Each: "
        '{"title": "...", "authors": ["family names"], "year": 1999, "venue": "...", "doi": "", '
        f'"topic": one of {list(ROLES)}, "why": "what the team would use from it"}}],\n'
        f' "queries": [up to {MAX_QUERIES} short keyword queries for a bibliographic search engine: the problem '
        "class with its distinguishing features and the most promising solution methods]}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _parse_plan(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("the reply must be one JSON object")
    known = data.get("known_works") or []
    if not isinstance(known, list):
        raise ValueError('"known_works" must be a list')
    works = []
    for row in known[:MAX_KNOWN]:
        if isinstance(row, dict) and str(row.get("title") or "").strip():
            works.append(_claim(row) | {"topic": _str(row.get("topic"), 40).lower() or "related",
                                        "why": _str(row.get("why"), 400)})
    source = data.get("source") if isinstance(data.get("source"), dict) else None
    queries = data.get("queries") if isinstance(data.get("queries"), list) else []
    return {"problem_class": _str(data.get("problem_class"), 200),
            "source": _claim(source) if source and str(source.get("title") or "").strip() else None,
            "known_works": works,
            "queries": [_str(q, 200) for q in queries if isinstance(q, str) and q.strip()][:MAX_QUERIES]}


def _pool_text(pool: list[dict]) -> str:
    lines = []
    for r in pool:
        authors = list(r.get("authors") or [])
        names = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
        status = "verified" if r.get("status") == "verified" else "UNVERIFIED"
        meta = "; ".join(x for x in (names, r.get("venue") or "", f"doi:{r['doi']}" if r.get("doi") else "",
                                      f"cited {r['citations']}" if r.get("citations") else "") if x)
        lines.append(f"{r['cid']} [{status}; found via {r.get('found') or r.get('source')}] {r.get('title')} "
                     f"({r.get('year') or 'n.d.'}). {meta}")
        if r.get("claim_note"):
            lines.append(f"   Planner's note: {r['claim_note']}")
        abstract = " ".join((r.get("abstract") or "").split())
        if abstract:
            lines.append(f"   Abstract: {abstract[:1200]}" + ("..." if len(abstract) > 1200 else ""))
    return "\n".join(lines)


def synthesis_messages(problem: Problem, hint: str | None, stats: str, plan: dict, pool: list[dict],
                       source_cid: str | None) -> list[dict]:
    source_line = (f"The source paper was identified as {source_cid} (checked against Crossref metadata)."
                   if source_cid else f"The source paper{' for ' + hint if hint else ''} was not identified "
                   "in the databases; say what you know about it, if anything, and label it as model knowledge.")
    user = (
        f"{problem.spec_text()}\n## Public instances (structure only)\n{stats}\n\n"
        f"## Problem class (planner)\n{plan.get('problem_class') or 'unknown'}\n\n"
        f"## Records found (ids C1, C2, ...)\n{source_line}\n"
        "'verified' records exist in bibliographic databases; 'UNVERIFIED' ones were named from memory and "
        "could not be found (do not present their content as fact). Abstracts are shown where the database has "
        "them; records without one are known by title only.\n\n"
        f"{_pool_text(pool) or '(none)'}\n\n"
        "## Task\nWrite the literature dossier for the team. Keep only works that help solve THIS challenge "
        "within its limits. Prefer methods that reach a good feasible solution fast in pure Python on 2 cores "
        "(constructive heuristics, local search, large-neighbourhood search, matheuristics with small "
        "HiGHS/CP-SAT subproblems, compact MIP/CP-SAT models when instances are small); when a paper relied on "
        "a commercial solver or hours of CPU, say what transfers and what does not.\n"
        "Reply with one JSON object in a ```json block:\n"
        "{\n"
        ' "problem_class": "...",\n'
        ' "source": "C<k> of the source paper, or null",\n'
        ' "variant_differences": [{"text": "how the published variant differs from this challenge (objective, '
        'constraints, data, sizes) and that the challenge rule is followed", "basis": "abstract | model knowledge"}],\n'
        f' "entries": [{{"ref": "C<k>", "role": one of {list(ROLES)}, "contribution": "what the team uses from '
        'it, concretely (do not repeat its citation)", "basis": "abstract | model knowledge | title only"}],\n'
        f' "extra_works": [at most {MAX_EXTRA} important works missing from the records, each {{"ref": "X1", '
        '"title": "...", "authors": ["family names"], "year": 1999, "venue": "...", "doi": "", "role": "...", '
        '"contribution": "...", "basis": "model knowledge"}} (they will be checked)],\n'
        ' "methods": [{"name": "...", "kind": "exact | heuristic | metaheuristic | matheuristic | decomposition | '
        'dp | constructive", "summary": "...", "fit": "why it does or does not fit 10-300 s, 2 vCPU, pure Python '
        'with open-source solvers on instances up to ten times the public sizes", "implementation_notes": '
        '"data structures, phases, parameters and pitfalls a programmer needs", "sources": ["C<k>", "X<k>"]}],\n'
        ' "ideas": {"construction": [{"text": "...", "sources": ["C<k>"]}], "neighbourhoods": [{"text": "...", '
        '"sources": []}], "repair": [{"text": "...", "sources": []}]},\n'
        ' "inequalities": [{"family": "...", "statement": "...", "validity": "when it is valid for this '
        'challenge", "separation": "how to find violated members", "sources": []}],\n'
        ' "decompositions": [{"name": "...", "summary": "...", "fit": "...", "sources": []}],\n'
        ' "preprocessing": [{"text": "...", "sources": []}],\n'
        ' "bounds": [{"text": "...", "sources": []}],\n'
        ' "benchmarks": {"literature": "published instance sets and sizes, hardware and run times", "challenge": '
        '"the public instance sizes here", "implications": "what this means for the method choice"}\n'
        "}\n"
        "Rules: cite sources only by the ids above (C<k>) or your extra works (X<k>); an empty sources list means "
        "your own knowledge without a source and is labelled UNVERIFIED. Order methods from most to least "
        "promising for the whole input family. For each, identify a transferable mechanism, the hidden "
        "assumption most likely to fail here, its scaling cost and a test that would disprove the transfer. "
        "Distinguish a paper's reported idea from your own proposed adaptation. Be concrete and brief.")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def _items(value, fields: tuple[str, ...]) -> list[dict]:
    out = []
    for row in value if isinstance(value, list) else []:
        if isinstance(row, str):
            row = {fields[0]: row}
        if not isinstance(row, dict) or not _str(row.get(fields[0])):
            continue
        item = {f: _str(row.get(f), 1500) for f in fields if row.get(f) not in (None, "")}
        srcs = row.get("sources") or []
        item["sources"] = [str(s).strip().upper() for s in (srcs if isinstance(srcs, list) else [srcs]) if str(s).strip()]
        out.append(item)
    return out


def _parse_synthesis(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("the reply must be one JSON object")
    if not isinstance(data.get("entries"), list) or not isinstance(data.get("methods"), list):
        raise ValueError('"entries" and "methods" must be lists')
    entries = []
    for row in data["entries"]:
        if isinstance(row, dict) and str(row.get("ref") or "").strip():
            entries.append({"ref": str(row["ref"]).strip().upper(), "role": _str(row.get("role"), 40).lower() or "related",
                            "contribution": _str(row.get("contribution"), 800),
                            "basis": _str(row.get("basis"), 40).lower() or "model knowledge"})
    extra = []
    for k, row in enumerate(data.get("extra_works") or [], 1):
        if isinstance(row, dict) and str(row.get("title") or "").strip() and len(extra) < MAX_EXTRA:
            ref = str(row.get("ref") or f"X{k}").strip().upper()
            extra.append(_claim(row) | {"ref": ref, "role": _str(row.get("role"), 40).lower() or "related",
                                        "contribution": _str(row.get("contribution"), 800),
                                        "basis": _str(row.get("basis"), 40).lower() or "model knowledge"})
    ideas = data.get("ideas") if isinstance(data.get("ideas"), dict) else {}
    variant = []
    for row in data.get("variant_differences") or []:
        if isinstance(row, str) and row.strip():
            variant.append({"text": _str(row, 800), "basis": "model knowledge"})
        elif isinstance(row, dict) and _str(row.get("text")):
            variant.append({"text": _str(row.get("text"), 800), "basis": _str(row.get("basis"), 40) or "model knowledge"})
    bench = data.get("benchmarks") if isinstance(data.get("benchmarks"), dict) else {}
    source = data.get("source")
    return {
        "problem_class": _str(data.get("problem_class"), 200),
        "source": str(source).strip().upper() if isinstance(source, str) and source.strip() else None,
        "variant_differences": variant, "entries": entries, "extra_works": extra,
        "methods": _items(data["methods"], ("name", "kind", "summary", "fit", "implementation_notes")),
        "ideas": {k: _items(ideas.get(k), ("text",)) for k in ("construction", "neighbourhoods", "repair")},
        "inequalities": _items(data.get("inequalities"), ("family", "statement", "validity", "separation")),
        "decompositions": _items(data.get("decompositions"), ("name", "summary", "fit")),
        "preprocessing": _items(data.get("preprocessing"), ("text",)),
        "bounds": _items(data.get("bounds"), ("text",)),
        "benchmarks": {k: _str(bench.get(k), 1200) for k in ("literature", "challenge", "implications") if bench.get(k)},
    }


# ------------------------------------------------------------------------------------------ retrieval


def _identify(lib: literature.Library, hint: str | None, guess: dict | None, topic: str) -> tuple[dict | None, dict]:
    """The source paper's record and how it was found. Generic: the id's author and year plus the
    planner's guess; the record must carry the hinted author and a year within 2 of the hinted year."""
    surname, year = (hint.rsplit(" ", 1) + [None])[:2] if hint else (None, None)
    year = _year(year)
    tried: list[str] = []

    def acceptable(record: dict) -> bool:
        if surname and literature.authors_agree([surname], record.get("authors") or []) is not True:
            return False
        if year and isinstance(record.get("year"), int) and abs(record["year"] - year) > 2:
            return False
        return True

    if guess:
        verdict = lib.verify(guess)
        record = verdict.get("record")
        if verdict["status"] == "verified" and record and acceptable(record):
            return record, {"how": f"planner's guess checked on {verdict['via']}", "score": verdict["score"]}
        if verdict.get("note"):
            tried.append(f"planner's guess: {verdict['note']}")
    if surname and year:
        text = " ".join(x for x in ((guess or {}).get("title", ""), topic) if x)
        words = literature.keywords(text)
        rows = lib.crossref_search(text[:250], 10, author=surname, years=(year - 1, year + 1))
        scored = []
        for record in rows:
            if not acceptable(record):
                continue
            overlap = len(words & literature.keywords(record.get("title", "")))
            sim = literature.title_similarity((guess or {}).get("title", ""), record.get("title", "")) if guess else 0.0
            scored.append((sim >= 0.85, overlap, sim, record.get("citations") or 0, record))
        scored.sort(key=lambda s: s[:4], reverse=True)
        if scored and (scored[0][0] or scored[0][1] >= 2):
            best = scored[0]
            return best[4], {"how": "Crossref search by the id's author and year", "score": best[2],
                             "keyword_overlap": best[1]}
        tried += [f"{r.get('title')} ({r.get('year')})" for r in rows[:3]]
    return None, {"how": "", "candidates": tried}


def _relevant(rows: list[dict], words: set[str], minimum: int = 2) -> list[dict]:
    keep = []
    for r in rows:
        overlap = len(words & literature.keywords(r.get("title", "") + " " + (r.get("abstract") or "")[:300]))
        if overlap >= minimum:
            keep.append(r | {"overlap": overlap})
    return keep


def retrieve(problem: Problem, plan: dict, hint: str | None, lib: literature.Library, log=print) -> dict:
    """Source paper, checked known works, topic results and citing works (each list of records)."""
    topic = " ".join(x for x in (problem.name, plan.get("problem_class") or "") if x)
    words = literature.keywords(topic + " " + " ".join(plan.get("queries") or []))
    with ThreadPoolExecutor(max_workers=3) as pool:
        f_source = pool.submit(_identify, lib, hint, plan.get("source"), topic)
        f_known = pool.submit(lib.verify_many, plan.get("known_works") or [])
        f_topic = pool.submit(lib.search, plan.get("queries") or [topic], 5)
        source, how = f_source.result()
        known = f_known.result()
        topical = f_topic.result()
    citing = []
    if source and source.get("doi"):
        citing = _relevant(lib.citing(source["doi"], limit=100), words, 2)
        citing.sort(key=lambda r: (r["overlap"], r.get("year") or 0), reverse=True)
        citing = citing[:MAX_CITING]
    return {"source": source, "source_how": how, "known": known, "topical": _relevant(topical, words, 2),
            "citing": citing}


def recover_abstracts(pool: list[dict], lib: literature.Library) -> None:
    """A metadata hit need not end the search. Try secondary indexes for the first six verified gaps."""
    missing = [r for r in pool if r["status"] == "verified" and r.get("title") and not r.get("abstract")]
    for paper in missing[:6]:
        for service, search in (("arxiv", lib.arxiv_search), ("openalex", lib.openalex_search),
                                ("semantic_scholar", lib.s2_search)):
            if not lib.available(service):
                continue
            matches = search(paper["title"], 3, **({"title": True} if service == "arxiv" else {}))
            for other in matches:
                if not other.get("abstract") or (paper.get("doi") and other.get("doi")
                                                  and paper["doi"] != other["doi"]):
                    continue
                if literature.judge(paper, other, service)["status"] == "verified":
                    paper.update(abstract=other["abstract"][:1200], abstract_via=service)
                    break
            if paper.get("abstract"):
                break


def _pool(plan: dict, found: dict) -> tuple[list[dict], str | None]:
    """Candidate records with ids C1.. (source first), deduplicated by DOI or title."""
    rows: list[dict] = []
    seen: set[str] = set()

    def add(record: dict, **extra) -> str | None:
        key = record.get("doi") or literature.normalize(record.get("title", ""))
        if key in seen:
            known = next(r for r in rows if (r.get("doi") or literature.normalize(r.get("title", ""))) == key)
            if not known.get("abstract") and record.get("abstract") and extra.get("status") == "verified" and \
                    literature.judge(known, record, "duplicate")["status"] == "verified":
                known.update(abstract=record["abstract"], abstract_via=record.get("source") or extra.get("found"))
            return known["cid"]
        if not key or len(rows) >= MAX_POOL:
            return None
        seen.add(key)
        row = dict(record) | extra | {"cid": f"C{len(rows) + 1}"}
        rows.append(row)
        return row["cid"]

    source_cid = None
    if found.get("source"):
        source_cid = add(found["source"], status="verified", found=f"crossref ({found['source_how'].get('how')})",
                         origin="retrieved")
    for claim, verdict in zip(plan.get("known_works") or [], found.get("known") or []):
        note = f"{claim.get('topic')}: {claim.get('why')}" if claim.get("why") else claim.get("topic", "")
        if verdict["status"] == "verified" and verdict.get("record"):
            add(verdict["record"], status="verified", found=verdict["via"], origin="model, checked",
                claim_note=note, check=verdict["note"])
        else:
            add({"title": claim["title"], "authors": claim["authors"], "year": claim["year"], "venue": claim["venue"],
                 "doi": "", "abstract": "", "url": ""}, status="unverified", found="planner's memory (not found: "
                f"{verdict.get('note') or 'no match'})", origin="model, not found", claim_note=note,
                check=verdict.get("note", ""))
    for record in found.get("ejor", {}).get("records", []):
        how = "curated bibliography" if record.get("reading_only") else "Crossref journal search"
        add(record, status="verified", found=how, origin="EJOR")
    for record in found.get("citing") or []:
        add(record, status="verified", found="OpenCitations (cites the source paper)", origin="citing")
    for record in sorted(found.get("topical") or [], key=lambda r: (r.get("overlap", 0), r.get("citations") or 0),
                         reverse=True):
        add(record, status="verified", found=f"{record.get('source')} search", origin="retrieved")
    return rows, source_cid


# -------------------------------------------------------------------------------------------- assembly


def assemble(problem: Problem, hint: str | None, plan: dict, found: dict, pool: list[dict], source_cid: str | None,
             synth: dict, extra_checks: list[dict]) -> dict:
    """The dossier: selected records renumbered L1.. (source first), sources mapped, evidence labelled."""
    warnings: list[str] = []
    by_cid = {r["cid"]: r for r in pool}
    entries: list[dict] = []
    mapping: dict[str, str] = {}

    def add(ref: str, record: dict, **fields) -> None:
        if ref in mapping:
            return
        eid = f"L{len(entries) + 1}"
        mapping[ref] = eid
        if record.get("reading_only"):
            fields.update(basis="title only", contribution="Candidate for further reading")
        # A synthesis cannot have read the abstract of a work it first named in its reply.
        if fields.get("basis") not in {"model knowledge", "title only", "abstract"} or (
                fields.get("basis") == "abstract" and (ref not in by_cid or not record.get("abstract"))):
            fields["basis"] = "model knowledge"
            warnings.append(f"{eid}: unsupported evidence basis downgraded to model knowledge")
        entries.append({
            "id": eid, "title": record.get("title", ""), "authors": list(record.get("authors") or [])[:8],
            "year": record.get("year"), "venue": record.get("venue", ""), "doi": record.get("doi", ""),
            "url": record.get("url") or (f"https://doi.org/{record['doi']}" if record.get("doi") else ""),
            "status": record.get("status", "unverified"), "verified_by": record.get("found", ""),
            "check": record.get("check", ""), "origin": record.get("origin", ""),
            "abstract": (record.get("abstract") or "")[:1200], "abstract_via": record.get("abstract_via"), **fields})

    chosen_source = synth.get("source") if synth.get("source") in by_cid else None
    if source_cid and chosen_source and chosen_source != source_cid:
        warnings.append(f"the synthesis named {chosen_source} as the source; the database match {source_cid} is kept")
    if source_cid:
        chosen = next((e for e in synth["entries"] if e["ref"] == source_cid), {})
        add(source_cid, by_cid[source_cid], role="source", contribution=chosen.get("contribution", ""),
            basis=chosen.get("basis", "abstract" if by_cid[source_cid].get("abstract") else "model knowledge"))
    for e in synth["entries"]:
        if e["ref"] in by_cid:
            add(e["ref"], by_cid[e["ref"]], role=e["role"], contribution=e["contribution"], basis=e["basis"])
        elif not e["ref"].startswith("X"):
            warnings.append(f"entry {e['ref']} is not a record id; dropped")
    for work, verdict in zip(synth["extra_works"], extra_checks):
        record = dict(verdict.get("record") or {}) if verdict["status"] == "verified" else {
            "title": work["title"], "authors": work["authors"], "year": work["year"], "venue": work["venue"],
            "doi": ""}  # an unchecked DOI is not repeated as if it were real
        record |= {"status": verdict["status"], "found": f"{verdict.get('via') or 'not found'} (named by the synthesis)",
                   "origin": "model" + (", checked" if verdict["status"] == "verified" else ", not found"),
                   "check": verdict.get("note", "")}
        add(work["ref"], record, role=work["role"], contribution=work["contribution"], basis=work["basis"])

    included = {e["doi"] for e in entries if e.get("doi") and e["status"] == "verified"}
    for record in pool:
        if research.is_ejor(record) and record["status"] == "verified" and record["doi"] not in included:
            add(record["cid"], record, role="related", contribution="Candidate for further reading", basis="title only")
    status = {e["id"]: e["status"] for e in entries}

    def remap(items: list[dict], where: str) -> list[dict]:
        out = []
        for item in items:
            srcs = []
            for ref in item.get("sources") or []:
                if by_cid.get(ref, {}).get("reading_only"):
                    warnings.append(f"{where}: {ref} is a reading lead only. Citation dropped.")
                    continue
                if ref in mapping:
                    srcs.append(mapping[ref])
                elif ref in by_cid:  # cited but not listed as an entry: add it
                    add(ref, by_cid[ref], role="related", contribution="", basis="title only"
                        if not by_cid[ref].get("abstract") else "abstract")
                    status[mapping[ref]] = by_cid[ref].get("status", "unverified")
                    srcs.append(mapping[ref])
                else:
                    warnings.append(f"{where}: unknown source {ref} dropped")
            srcs = list(dict.fromkeys(srcs))
            evidence = "cited" if any(status.get(s) == "verified" for s in srcs) else "unverified"
            out.append(dict(item, sources=srcs, evidence=evidence))
        return out

    ideas = {k: remap(v, f"ideas.{k}") for k, v in synth["ideas"].items()}
    methods = remap(synth["methods"], "methods")
    lists = {k: remap(synth[k], k) for k in ("inequalities", "decompositions", "preprocessing", "bounds")}

    def retext(text: str) -> str:
        """Record ids in free text (C3, X1) become dossier ids; a record named only in text is added."""
        def swap(match: re.Match) -> str:
            ref = match.group(0)
            if ref not in mapping and ref in by_cid:
                add(ref, by_cid[ref], role="related", contribution="",
                    basis="abstract" if by_cid[ref].get("abstract") else "title only")
            return mapping.get(ref, ref)
        return re.sub(r"\b[CX]\d+\b", swap, text) if isinstance(text, str) else text

    def retext_all(value):
        if isinstance(value, str):
            return retext(value)
        if isinstance(value, list):
            return [retext_all(v) for v in value]
        if isinstance(value, dict):
            return {k: (v if k in ("sources", "evidence") else retext_all(v)) for k, v in value.items()}
        return value

    variant = retext_all(synth["variant_differences"])
    ideas, methods, lists = retext_all(ideas), retext_all(methods), retext_all(lists)
    benchmarks = retext_all(synth["benchmarks"])
    for e in entries:
        e["contribution"] = retext(e.get("contribution", ""))
    result = {
        "version": VERSION, "problem": problem.slug, "name": problem.name, "spec_hash": spec_hash(problem),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "paper_hint": hint,
        "problem_class": synth.get("problem_class") or plan.get("problem_class", ""),
        "source": _source_block(hint, found, mapping.get(source_cid or ""), entries),
        "variant_differences": variant,
        "entries": entries,
        "methods": methods, "ideas": ideas, **lists,
        "benchmarks": benchmarks, "warnings": warnings,
    }
    return result


def _source_block(hint: str | None, found: dict, eid: str | None, entries: list[dict]) -> dict:
    record = found.get("source")
    how = found.get("source_how") or {}
    if record and eid:
        return {"status": "found", "id": eid, "doi": record.get("doi", ""), "title": record.get("title", ""),
                "year": record.get("year"), "authors": record.get("authors", [])[:8], "venue": record.get("venue", ""),
                "how": how.get("how", ""), "abstract_available": bool(record.get("abstract"))}
    return {"status": "not found" if hint else "no author-year hint in the problem id",
            "note": "no bibliographic record matched the id's author and year" if hint else
                    "the problem id names no source paper", "candidates": how.get("candidates", [])}


# ---------------------------------------------------------------------------------------- the stage


def build(problem: Problem, ctx: Context, *, lib: literature.Library | None = None) -> dict:
    """Run the stage (two model calls, retrieval in between). Raises on an unusable model reply."""
    cfg = _settings(ctx)
    hint = paper_hint(problem.slug)
    stats = clip("\n\n".join(public_stats(problem, chars=900)) or "(no public instances)", 3000)
    memory = ""
    if ctx.memory is not None:
        try:
            memory = ctx.memory.digest(problem.name + " " + problem.statement[:400], exclude_problem=problem.slug,
                                       limit=5) or ""
        except Exception as error:  # noqa: BLE001 - memory is an aid
            ctx.log(f"literature: memory digest failed ({type(error).__name__})")
    priorities = research.agenda(ctx.experience)
    focus = research.text(priorities)
    messages = plan_messages(problem, hint, stats, memory)
    messages[-1]["content"] += ("\n\n" + focus + "\nPrioritize improvements to the existing method. "
        "Search EJOR for the problem, its main bottleneck and transferable improvements. "
        "Use only public domain terms in queries. Never include solver labels, local identifiers or case details.")
    started = time.time()
    seconds = float(cfg.get("seconds", 240))
    policy = combined.author_policy(ctx.settings)
    if policy and policy.implementation_review:
        seconds -= min(40.0, seconds / 4)  # leave retrieval time for the child without increasing the stage cap
    plan = {}
    try:
        plan = _ask_json(ctx, f"{ROLE}:plan", messages, _parse_plan)
    finally:
        # A broken planner must not silently drop the journal review.
        lib = lib or literature.Library(_state_dir(ctx), seconds=min(seconds, ctx.budget.remaining_s()),
                                    cache_days=0 if policy else float(cfg.get("cache_days", 30)), log=ctx.log)
        journal = research.journal(lib, problem, plan, priorities)
        ctx.save(f"{dossiers.FOLDER}/ejor.json", journal)
    found = retrieve(problem, plan, hint, lib, ctx.log) | {"ejor": journal}
    pool, source_cid = _pool(plan, found)
    recover_abstracts(pool, lib)
    ctx.log(f"literature: source {'found' if source_cid else 'not found'}; {len(pool)} records "
            f"({sum(r['status'] == 'verified' for r in pool)} verified) for the synthesis")
    lib.pause()  # the time cap covers retrieval, not the model call
    messages = synthesis_messages(problem, hint, stats, plan, pool, source_cid)
    messages[-1]["content"] += ("\n\n" + focus + "\nInclude relevant European Journal of Operational Research "
        "records (target three). Connect each supported idea to one bottleneck, the component to change, "
        "and a falsifiable comparison with the unchanged parent. Use title-only records solely as reading leads.")
    synth = _ask_json(ctx, f"{ROLE}:synthesize", messages, _parse_synthesis)
    lib.resume(minimum=EXTRA_CHECK_S)
    extra_checks = lib.verify_many(synth["extra_works"]) if synth["extra_works"] else []
    result = assemble(problem, hint, plan, found, pool, source_cid, synth, extra_checks)
    result["ejor"] = journal
    if journal["live_hits"] < journal["target"]:
        result["warnings"].append(f"EJOR search: {journal['status']}, {journal['live_hits']} verified topical hits "
                                  f"out of {journal['target']} targeted. See ejor.json for queries and errors.")
    result["retrieval"] = lib.summary() | {"queries": plan.get("queries", []), "records": len(pool),
                                           "stage_seconds": round(time.time() - started, 1)}
    ctx.save(f"{dossiers.FOLDER}/retrieval.json", {"plan": plan, "pool": pool, "found": {
        "source": found.get("source"), "source_how": found.get("source_how"),
        "known": found.get("known"), "citing": found.get("citing"), "topical": found.get("topical")},
        "synthesis": synth, "extra_checks": extra_checks, "services": lib.summary()})
    return result


def review(problem: Problem, ctx: Context, *, force: bool = False) -> dict | None:
    """The run's dossier: <run>/literature/dossier.json if present (resume), else a reused dossier for the
    same statement (state cache, when [literature] reuse is on), else a new one. Saves it, adds a research
    memory record for new dossiers, and returns it. Returns None when the stage fails (A1 then works
    without it); a spent wall-clock budget is re-raised."""
    cfg = _settings(ctx)
    if not force:
        existing = dossiers.load(ctx.run_dir)
        if existing and existing.get("ejor"):
            return existing
    policy = combined.author_policy(ctx.settings)

    def finish(papers):
        fallback = ctx.run_dir / dossiers.FOLDER / "ejor.json"
        if not papers and policy and fallback.is_file():
            journal = json.loads(fallback.read_text())
            entries = [dict(r, id=f"L{i}", status="verified", origin="EJOR", verified_by=r.get("source") or "Crossref",
                            basis="title only", role="related", contribution="Candidate for further reading")
                       for i, r in enumerate(journal["records"], 1)]
            papers = {"version": VERSION, "problem": problem.slug, "name": problem.name,
                      "spec_hash": spec_hash(problem), "entries": entries, "ejor": journal,
                      "warnings": ["Paper synthesis unavailable. Journal records are reading leads only."]}
        result = papers
        if policy and policy.implementation_review:
            # The child runs once before the two formulations, even when the parent reused its academic work.
            base = papers or {"version": VERSION, "problem": problem.slug, "name": problem.name,
                              "spec_hash": spec_hash(problem), "entries": [], "warnings": ["Paper stage unavailable"]}
            report = a1_implementations.review(problem, base, ctx, _state_dir(ctx), cfg)
            ctx.save(f"{dossiers.FOLDER}/implementations.json", report)
            ctx.log(f"literature: implementation review {report['status']} ({len(report['sources'])} source excerpts)")
            if papers or report["findings"]:
                result = base | {"implementations": report}
        if result:
            result = dict(result, experiments=research.experiments(result, research.agenda(ctx.experience)))
            dossiers.save(ctx.run_dir, result)
            ctx.log(f"literature: {'reused dossier ' if result.get('reused_from') else ''}{dossiers.summary(result)}")
        return result

    cache = _state_dir(ctx) / "dossiers" / f"{problem.slug}-{spec_hash(problem)}.json"
    if not force and not policy and cfg.get("reuse", True):
        try:
            age = time.time() - cache.stat().st_mtime
            reused = json.loads(cache.read_text()) if age < 86400 * float(cfg.get("cache_days", 30)) else None
        except (OSError, ValueError):
            reused = None
        if (isinstance(reused, dict) and reused.get("version") == VERSION and isinstance(reused.get("entries"), list)
                and reused.get("ejor")):
            ctx.save(f"{dossiers.FOLDER}/ejor.json", reused["ejor"])
            reused["reused_from"] = str(cache)
            return finish(reused)
    try:
        result = build(problem, ctx)
    except BudgetExceeded as error:
        if ctx.budget.remaining_s() <= 0:
            raise
        ctx.log(f"literature: paper stage stopped ({error})")
        return finish(None)
    except Exception as error:  # noqa: BLE001 - the dossier is an aid; A1 continues without it
        ctx.log(f"literature: paper stage failed ({type(error).__name__}: {str(error)[:300]})")
        return finish(None)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    except OSError:
        pass
    if ctx.memory is not None:
        try:
            ctx.memory.add("literature", dossiers.memory_record(result), problem=problem.slug)
        except Exception as error:  # noqa: BLE001
            ctx.log(f"literature: memory update failed ({type(error).__name__})")
    return finish(result)


# ------------------------------------------------------------------------------------------------ CLI


def main(argv=None) -> None:
    from fora import problem as problem_loader
    from fora.memory import Memory

    parser = argparse.ArgumentParser(prog="python -m fora.agents.a1_literature",
                                     description="Build the literature dossier for problems (no solvers run).")
    parser.add_argument("slugs", nargs="*", help="problem ids (default: every problem in the data folder)")
    parser.add_argument("--data", help="data folder holding problems/<slug>/ (default: data/)")
    parser.add_argument("--out", help="output folder (default: runs/_literature/<time>/)")
    parser.add_argument("--force", action="store_true", help="build anew even if a reusable dossier exists")
    parser.add_argument("--parallel", type=int, default=4)
    args = parser.parse_args(argv)
    settings = config.load()
    data = Path(args.data).resolve() if args.data else settings.data_dir
    slugs = args.slugs or sorted(p.name for p in (data / "problems").iterdir() if (p / "problem.json").is_file())
    out = Path(args.out) if args.out else settings.runs_dir / "_literature" / time.strftime("%Y%m%d-%H%M%S")
    memory = Memory(settings.state_dir)
    lock = threading.Lock()
    rows: dict[str, dict] = {}

    def one(slug: str) -> None:
        problem = problem_loader.load(data / "problems" / slug)

        def log(message: str) -> None:
            with lock:
                print(f"[{slug}] {message}", flush=True)

        run_dir = out / slug
        run_dir.mkdir(parents=True, exist_ok=True)
        ctx = Context(run_dir=run_dir, settings=settings, python=sys.executable,
                      budget=Budget({ROLE: int(settings.budget["calls"].get(ROLE, 4))}), memory=memory, log=log)
        result = review(problem, ctx, force=args.force)
        rows[slug] = {"summary": dossiers.summary(result), "calls": ctx.budget.used.get(ROLE, 0),
                      "source": (result or {}).get("source"),
                      "verified": len(dossiers.verified(result)), "entries": len((result or {}).get("entries") or []),
                      "methods": [m.get("name") for m in (result or {}).get("methods") or []][:3]}

    with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
        for future in [pool.submit(one, s) for s in slugs]:
            try:
                future.result()
            except Exception as error:  # noqa: BLE001
                print(f"error: {type(error).__name__}: {error}", flush=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    for slug in slugs:
        row = rows.get(slug) or {}
        print(f"{slug}: {row.get('summary')}; calls {row.get('calls')}; top methods {row.get('methods')}")
    print(f"written to {out}")


if __name__ == "__main__":
    main()
